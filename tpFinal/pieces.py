from config import PIECE_CONF, PIECE_IMGSZ


def class_to_letter(name):
    name = str(name).lower()
    color = "white" if "white" in name else "black"
    piece_letters = {
        "pawn": "p", "knight": "n", "bishop": "b",
        "rook": "r", "queen": "q", "king": "k",
    }
    piece = next((key for key in piece_letters if key in name), None)
    if piece is None:
        return None
    letter = piece_letters[piece]
    return letter.upper() if color == "white" else letter


def detect_pieces(piece_model, img_bgr):
    result = piece_model.predict(img_bgr, conf=PIECE_CONF, imgsz=PIECE_IMGSZ, verbose=False)[0]
    if result.boxes is None:
        return []
    detections = []
    for box in result.boxes:
        coords = box.xyxy[0].detach().cpu().tolist()
        conf = float(box.conf[0].item())
        class_id = int(box.cls[0].item())
        name = result.names[class_id]
        letter = class_to_letter(name)
        if letter:
            detections.append((*coords, conf, letter))
    return detections
