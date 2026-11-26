import cv2
import gradio as gr
import numpy as np
from ultralytics import YOLO

import fen
import homography
import pieces
import visualize
from config import (
    CORNER_CONF,
    CORNER_IMGSZ,
    CORNER_MODEL_PATH,
    PIECE_MODEL_PATH,
)


def _load_model(path):
    if not path.exists():
        return None
    try:
        return YOLO(str(path))
    except Exception as exc:
        print(f"Could not load model {path}: {exc}")
        return None


# Load both local checkpoints once when the application starts.
piece_model = _load_model(PIECE_MODEL_PATH)
corner_model = _load_model(CORNER_MODEL_PATH)


def _ordered_corners(points):
    points = np.asarray(points, dtype=np.float32)
    if points.ndim != 2 or points.shape[0] < 4 or points.shape[1] != 2:
        return None
    sums = points[:, 0] + points[:, 1]
    diffs = points[:, 1] - points[:, 0]
    return np.array([
        points[np.argmin(sums)], points[np.argmin(diffs)],
        points[np.argmax(sums)], points[np.argmax(diffs)],
    ], dtype=np.float32)


def _outer_corners_from_pose(points):
    """Map the dataset's first four labeled points to TL, TR, BR, BL.

    The corner-2 dataset orders its outer points as TL, BL, BR, TR, followed
    by the four inner reference points. Using those fixed indices avoids an
    unrelated inner point or a noisy prediction changing which points define
    the homography.
    """
    points = np.asarray(points, dtype=np.float32)
    if points.ndim != 2 or points.shape[0] < 4 or points.shape[1] != 2:
        return None
    return points[[0, 3, 2, 1]].copy()


def _refined_outer_corners(points):
    """Outer 8x8 grid corners (TL, TR, BR, BL) from the 8 predicted keypoints.

    Points 0-3 are the grid corners (TL, BL, BR, TR); points 4-7 are the corners
    of the inner 6x6 region, i.e. inset by exactly one square. Fitting one
    homography to all 8 correspondences averages out per-point error, then the
    grid corners are projected back into the image.
    """
    points = np.asarray(points, dtype=np.float32)
    if points.ndim != 2 or points.shape[0] < 8 or points.shape[1] != 2:
        return _ordered_corners(points)
    order = [0, 3, 2, 1]  # TL, TR, BR, BL
    outer = points[:4][order]
    inner = points[4:8][order]
    # Canonical grid units: 8x8 board, inner points at 1 and 7.
    dst_outer = np.array([[0, 0], [8, 0], [8, 8], [0, 8]], dtype=np.float32)
    dst_inner = np.array([[1, 1], [7, 1], [7, 7], [1, 7]], dtype=np.float32)
    src = np.vstack([outer, inner])
    dst = np.vstack([dst_outer, dst_inner])
    H, _ = cv2.findHomography(dst, src, 0)
    if H is None:
        return outer.copy()
    refined = cv2.perspectiveTransform(dst_outer.reshape(-1, 1, 2), H).reshape(-1, 2)
    return refined.astype(np.float32)


def _draw_corner_points(photo_rgb, points, color=(255, 0, 0), connect=False):
    if photo_rgb is None:
        return None
    preview = photo_rgb.copy()
    points = np.asarray(points, dtype=np.float32).reshape(-1, 2)
    for index, (x, y) in enumerate(points):
        center = (int(round(x)), int(round(y)))
        cv2.circle(preview, center, 12, color, -1, cv2.LINE_AA)
        cv2.putText(preview, str(index + 1), (center[0] + 10, center[1] - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    if connect and len(points) == 4:
        polygon = np.round(points).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(preview, [polygon], True, (0, 255, 0), 3, cv2.LINE_AA)
    return preview


def detect_board_corners(photo_rgb):
    if photo_rgb is None:
        return [], "manual", None, "Upload a board photo to detect its corners."
    if corner_model is None:
        return [], "manual", photo_rgb.copy(), (
            f"Corner model not found at {CORNER_MODEL_PATH}. "
            "Mark the four outer playing-surface corners manually."
        )

    # Gradio supplies RGB arrays; Ultralytics expects OpenCV arrays in BGR order.
    photo_bgr = cv2.cvtColor(photo_rgb, cv2.COLOR_RGB2BGR)
    # The corner model was trained on Roboflow exports that STRETCH every image
    # to CORNER_IMGSZ x CORNER_IMGSZ (no letterboxing). Reproduce that, then map
    # keypoints back to the original resolution.
    height, width = photo_rgb.shape[:2]
    stretched = cv2.resize(photo_bgr, (CORNER_IMGSZ, CORNER_IMGSZ), interpolation=cv2.INTER_AREA)
    result = corner_model.predict(
        stretched, conf=CORNER_CONF, imgsz=CORNER_IMGSZ, verbose=False
    )[0]
    keypoints = result.keypoints
    if keypoints is None or keypoints.xy is None or len(keypoints.xy) == 0:
        return [], "manual", photo_rgb.copy(), (
            "The corner model did not return four points. "
            "Mark the corners manually or try another photo."
        )

    # Use the board instance with the highest confidence when several are returned.
    if result.boxes is not None and len(result.boxes) == len(keypoints.xy):
        best_id = int(result.boxes.conf.argmax().item())
    else:
        best_id = 0
    all_points = keypoints.xy[best_id].detach().cpu().numpy().astype(np.float32)
    all_points *= np.array([width / CORNER_IMGSZ, height / CORNER_IMGSZ], dtype=np.float32)
    if all_points.ndim != 2 or all_points.shape[0] < 4 or all_points.shape[1] != 2 or not np.isfinite(all_points).all():
        return [], "manual", photo_rgb.copy(), (
            "The corner model returned invalid keypoints. Mark the corners manually."
        )
    points = _refined_outer_corners(all_points)
    if points is None:
        return [], "manual", photo_rgb.copy(), (
            "The corner model returned invalid keypoints. Mark the corners manually."
        )

    # Snap the model's corners to the checkerboard's actual grid lines.
    try:
        snapped = homography.refine_corners(photo_bgr, points)
        diagonal = np.hypot(width, height)
        if np.isfinite(snapped).all() and np.linalg.norm(snapped - points, axis=1).max() < 0.1 * diagonal:
            points = snapped.astype(np.float32)
    except Exception as exc:
        print(f"Corner refinement skipped: {exc}")

    points[:, 0] = np.clip(points[:, 0], 0, width - 1)
    points[:, 1] = np.clip(points[:, 1], 0, height - 1)
    preview = _draw_corner_points(photo_rgb, points, color=(255, 0, 0), connect=True)
    status = (
        "Four corners detected automatically. Click the image to replace them "
        "manually, or analyze this position."
    )
    return points.tolist(), "model", preview, status


def record_corner(photo_rgb, selected_points, source, event: gr.SelectData):
    points = list(selected_points or [])
    if photo_rgb is None:
        return points, source, None, "Upload a board image first."

    # The first click after automatic detection starts a fresh manual selection.
    if source == "model":
        points = []
        source = "manual"
    if len(points) >= 4:
        return points, source, _draw_corner_points(photo_rgb, points), "Four corners are marked. Clear them to start over."
    if not isinstance(event.index, (tuple, list)) or len(event.index) < 2:
        return points, source, _draw_corner_points(photo_rgb, points), "Could not read the click position; click the image again."

    x, y = map(float, event.index[:2])
    height, width = photo_rgb.shape[:2]
    x = float(np.clip(x, 0, width - 1))
    y = float(np.clip(y, 0, height - 1))
    if any(np.hypot(x - px, y - py) < 8 for px, py in points):
        return points, source, _draw_corner_points(photo_rgb, points), "That point is too close to an existing mark; click a different corner."

    points.append((x, y))
    preview = _draw_corner_points(photo_rgb, points)
    if len(points) == 4:
        message = "Four manual corners marked. Click Analyze."
    else:
        message = f"Marked {len(points)} of 4 corners. Click the outer playing-surface corners."
    return points, source, preview, message


def reset_corners(photo_rgb):
    if photo_rgb is None:
        return [], "manual", None, "Upload a board image, then click its four outer playing-surface corners."
    return [], "manual", photo_rgb.copy(), "Click the four outer playing-surface corners. Click order does not matter."


def analyze_photo(photo_rgb, turn_label, castling, en_passant, white_direction, selected_points, corner_source):
    if photo_rgb is None:
        return None, "", "Upload a board photo", "", "No image was provided."
    if piece_model is None:
        return photo_rgb, "", "Piece model not found", "", f"Place the piece model at {PIECE_MODEL_PATH}."
    if len(selected_points or []) != 4:
        count = len(selected_points or [])
        return photo_rgb, "", "Four board corners are required", "", f"Available corners: {count}/4"

    img_bgr = cv2.cvtColor(photo_rgb, cv2.COLOR_RGB2BGR)
    board_corners = np.asarray(selected_points, dtype=np.float32)
    # Pose output is already in label order; manual click order is arbitrary.
    if corner_source != "model":
        board_corners = _ordered_corners(board_corners)
    if board_corners is None:
        return photo_rgb, "", "Could not use the selected corners", "", "Expected four image points."

    detections = pieces.detect_pieces(piece_model, img_bgr)
    H, grid = homography.find_best_orientation(board_corners, detections, white_direction)
    turn = "w" if turn_label == "White" else "b"
    position = fen.grid_to_fen(grid, turn, "".join(castling or []), en_passant)
    valid, message = fen.is_valid_fen(position)
    if not valid and en_passant != "-":
        # An en passant square that contradicts the position is dropped.
        position = fen.grid_to_fen(grid, turn, "".join(castling or []))
        valid, message = fen.is_valid_fen(position)
    skipped = set(castling or []) - set(fen.possible_castling(grid))
    if skipped:
        message += f" (castling ignored, pieces not on home squares: {''.join(sorted(skipped))})"
    result_image = visualize.draw_result(img_bgr, board_corners, H, grid)
    source_label = "corner model" if corner_source == "model" else "manual corners"
    debug_info = f"Corners: {source_label} (4); piece detections: {len(detections)}; occupied squares: {len(grid)}; white moves: {white_direction}"
    return result_image, position, message, fen.lichess_url(position), debug_info


def recheck_fen(position):
    _, message = fen.is_valid_fen(position)
    return message, fen.lichess_url(position) if position.strip() else ""


with gr.Blocks() as demo:
    gr.Markdown("# Chess Position Analyzer")
    gr.Markdown("Upload a board photo. The corner model finds the four outer corners automatically; click the image to replace them manually if needed.")
    piece_status = f"loaded {PIECE_MODEL_PATH.name}" if piece_model is not None else f"missing ({PIECE_MODEL_PATH})"
    corner_status_text = f"loaded {CORNER_MODEL_PATH.name}" if corner_model is not None else f"missing ({CORNER_MODEL_PATH})"
    gr.Markdown(
        f"Models: pieces **{piece_status}**; corners **{corner_status_text}** "
        f"(confidence threshold: {CORNER_CONF})"
    )
    with gr.Row():
        image_input = gr.Image(type="numpy", label="Board photo", interactive=True)
        corner_preview = gr.Image(label="Corner detection")
        result_image = gr.Image(label="Detected position")
    corner_state = gr.State([])
    corner_source_state = gr.State("manual")
    with gr.Row():
        corner_status = gr.Textbox(label="Corner status", interactive=False)
        clear_button = gr.Button("Mark corners manually")
    with gr.Row():
        turn_input = gr.Radio(["White", "Black"], value="White", label="Side to move")
        white_direction_input = gr.Radio(
            ["Up", "Down", "Left", "Right"], value="Up",
            label="Direction white moves in the photo",
        )
    with gr.Row():
        castling_input = gr.CheckboxGroup(
            fen.CASTLING_CHOICES, value=[flag for _, flag in fen.CASTLING_CHOICES],
            label="Castling rights (impossible ones are ignored automatically)",
        )
        en_passant_input = gr.Dropdown(
            ["-", *"abcdefgh"], value="-",
            label="En passant file (pawn that just moved two squares)",
        )
    analyze_button = gr.Button("Analyze")
    fen_box = gr.Textbox(label="FEN", lines=2)
    status_box = gr.Textbox(label="Status", interactive=False)
    lichess_box = gr.Textbox(label="Lichess analysis link", interactive=False)
    debug_box = gr.Textbox(label="Analysis details", lines=2, interactive=False)

    image_input.change(
        detect_board_corners,
        image_input,
        [corner_state, corner_source_state, corner_preview, corner_status],
    )
    image_input.select(
        record_corner,
        [image_input, corner_state, corner_source_state],
        [corner_state, corner_source_state, corner_preview, corner_status],
    )
    clear_button.click(
        reset_corners,
        image_input,
        [corner_state, corner_source_state, corner_preview, corner_status],
    )
    analyze_button.click(
        analyze_photo,
        [image_input, turn_input, castling_input, en_passant_input, white_direction_input, corner_state, corner_source_state],
        [result_image, fen_box, status_box, lichess_box, debug_box],
    )
    fen_box.submit(recheck_fen, fen_box, [status_box, lichess_box])


if __name__ == "__main__":
    demo.launch(share=True)
