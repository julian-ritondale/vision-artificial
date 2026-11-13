import chess

from config import LICHESS_URL


def grid_to_fen(grid, turn):
    ranks = []
    for row in range(8):
        rank, empty = "", 0
        for col in range(8):
            piece = grid.get((row, col))
            if piece:
                if empty:
                    rank += str(empty)
                    empty = 0
                rank += piece
            else:
                empty += 1
        if empty:
            rank += str(empty)
        ranks.append(rank)
    return f"{'/'.join(ranks)} {turn} - - 0 1"


def is_valid_fen(fen):
    try:
        valid = chess.Board(fen).is_valid()
        return valid, "OK" if valid else "Invalid chess position"
    except Exception as error:
        return False, f"Invalid FEN: {error}"


def lichess_url(fen):
    return LICHESS_URL + fen.replace(" ", "_")
