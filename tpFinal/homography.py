import cv2
import numpy as np

from config import ANCHOR_OFFSET, BOARD_SIZE, SQUARE

DST = np.array([[0, 0], [BOARD_SIZE, 0], [BOARD_SIZE, BOARD_SIZE], [0, BOARD_SIZE]], dtype=np.float32)


def assign_to_squares(detections, H):
    if not detections:
        return {}
    anchors = np.array([[
        [(x1 + x2) / 2, y2 - ANCHOR_OFFSET * (y2 - y1)]
    ] for x1, y1, x2, y2, _, _ in detections], dtype=np.float32)
    projected = cv2.perspectiveTransform(anchors, H).reshape(-1, 2)
    grid = {}
    for detection, (x, y) in zip(detections, projected):
        x1, y1, x2, y2, conf, letter = detection
        col, row = int(x // SQUARE), int(y // SQUARE)
        if 0 <= row < 8 and 0 <= col < 8:
            square = (row, col)
            if square not in grid or conf > grid[square][0]:
                grid[square] = (conf, letter)
    return {square: value[1] for square, value in grid.items()}


# Number of corner rolls (corners are ordered TL, TR, BR, BL) that puts the
# 8th rank / black side at the top of the rectified board, per direction white
# moves in the photo.
WHITE_DIRECTION_ROTATION = {"Up": 0, "Left": 1, "Down": 2, "Right": 3}


def find_best_orientation(corners, detections, white_moves="Up"):
    k = WHITE_DIRECTION_ROTATION[white_moves]
    src = np.roll(corners, k, axis=0).astype(np.float32)
    H = cv2.getPerspectiveTransform(src, DST)
    return H, assign_to_squares(detections, H)


def project_points(points, H_inv):
    points = np.asarray(points, dtype=np.float32).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(points, H_inv).reshape(-1, 2)


def refine_corners(img_bgr, corners, search=0.45, iterations=3):
    """Snap the 8x8 grid to the checkerboard's real grid lines.

    Rectifies with the model's corners, then, per axis, finds the strongest edge
    near each of the 9 expected grid lines (within +-search squares) and fits a
    straight line x = a + b*i through them with a robust fit. The fitted outer
    lines give corrected corners, projected back into the photo.
    corners: TL, TR, BR, BL.
    """
    corners = np.asarray(corners, dtype=np.float32)
    for _ in range(iterations):
        corners = _refine_once(img_bgr, corners, search)
    return corners


def _fit_lines(profile, pad, sq, window):
    """Snap the 9 expected grid lines to profile peaks; robust linear fit -> (a, b)."""
    idx = np.arange(9, dtype=float)
    pos = np.array([
        pad + i * sq - window + int(np.argmax(profile[pad + i * sq - window:pad + i * sq + window + 1]))
        for i in range(9)
    ], dtype=float)
    keep = np.ones(9, bool)
    for _ in range(3):
        b, a = np.polyfit(idx[keep], pos[keep], 1)
        resid = np.abs(pos - (a + b * idx))
        keep = resid <= max(5.0, 2.5 * np.median(resid))
        if keep.sum() < 4:
            keep[:] = True
            break
    b, a = np.polyfit(idx[keep], pos[keep], 1)
    return a, b


def _refine_once(img_bgr, corners, search):
    pad, sq = 100, SQUARE
    size = BOARD_SIZE + 2 * pad
    H = cv2.getPerspectiveTransform(corners, DST + pad)
    warped = cv2.warpPerspective(img_bgr, H, (size, size))
    gray = cv2.GaussianBlur(cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY), (5, 5), 0).astype(np.float32)
    window = int(search * sq)
    half = 100  # half-height of each band, in rectified pixels
    # Two bands per axis give each outer edge a position at two places along it,
    # so edges that are tilted in the rectified view (a corner error) are
    # recovered as lines instead of being smeared out.
    fracs = (0.2, 0.8)
    lines = {}
    for axis in (0, 1):  # 0: vertical lines (x positions), 1: horizontal lines (y positions)
        grad = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1 - axis, axis, ksize=3))
        grad = grad if axis == 0 else grad.T  # now the line coordinate is always the column
        for f in fracs:
            c = int(pad + f * BOARD_SIZE)
            profile = np.convolve(grad[c - half:c + half, :].sum(axis=0), np.ones(5) / 5, mode="same")
            a, b = _fit_lines(profile, pad, sq, window)
            lines[(axis, f)] = (a, a + 8 * b, c)

    def edge(axis, k):
        # Edge k (0 = near, 1 = far) of the given axis as a homogeneous 2D line.
        pts = []
        for f in fracs:
            pos, along = lines[(axis, f)][k], lines[(axis, f)][2]
            pts.append((pos, along) if axis == 0 else (along, pos))
        p1, p2 = [np.array([x, y, 1.0]) for x, y in pts]
        return np.cross(p1, p2)

    left, right, top, bottom = edge(0, 0), edge(0, 1), edge(1, 0), edge(1, 1)

    def meet(l1, l2):
        p = np.cross(l1, l2)
        return p[:2] / p[2]

    new_dst = np.array([meet(left, top), meet(right, top), meet(right, bottom), meet(left, bottom)],
                       dtype=np.float32).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(new_dst, np.linalg.inv(H)).reshape(-1, 2)
