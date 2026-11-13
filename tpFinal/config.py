from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
PIECE_MODEL_PATH = MODELS_DIR / "pieces.pt"
if not PIECE_MODEL_PATH.exists():
    PIECE_MODEL_PATH = MODELS_DIR / "chess-piece-detector.pt"
CORNER_MODEL_PATH = MODELS_DIR / "corners.pt"
PIECE_CONF = 0.25
PIECE_IMGSZ = 640
CORNER_CONF = 0.05
CORNER_IMGSZ = 640
BOARD_SIZE = 800
SQUARE = 100
ANCHOR_OFFSET = 0.10
LICHESS_URL = "https://lichess.org/analysis/"
