import chess

from config import LICHESS_URL


CASTLING_RIGHTS = {
    "K": ("White O-O", (7, 4, "K"), (7, 7, "R")),
    "Q": ("White O-O-O", (7, 4, "K"), (7, 0, "R")),
    "k": ("Black O-O", (0, 4, "k"), (0, 7, "r")),
    "q": ("Black O-O-O", (0, 4, "k"), (0, 0, "r")),
}
CASTLING_CHOICES = [(label, flag) for flag, (label, _, _) in CASTLING_RIGHTS.items()]


def possible_castling(grid):
    """Rights whose king and rook stand on their home squares (row 0 = rank 8)."""
    possible = ""
    for flag, (_, king, rook) in CASTLING_RIGHTS.items():
        if grid.get(king[:2]) == king[2] and grid.get(rook[:2]) == rook[2]:
            possible += flag
    return possible


def en_passant_square(grid, turn, file_letter):
    """Target square for a pawn that just double-pushed, or '-' if impossible."""
    if not file_letter or file_letter == "-":
        return "-"
    col = "abcdefgh".index(file_letter)
    if turn == "w":  # black just pushed: pawn on rank 5, rank 6 and 7 empty
        pawn, behind, start, rank = (3, col), (2, col), (1, col), "6"
        ok = grid.get(pawn) == "p" and not grid.get(behind) and not grid.get(start)
    else:  # white just pushed: pawn on rank 4, rank 3 and 2 empty
        pawn, behind, start, rank = (4, col), (5, col), (6, col), "3"
        ok = grid.get(pawn) == "P" and not grid.get(behind) and not grid.get(start)
    return f"{file_letter}{rank}" if ok else "-"


def grid_to_fen(grid, turn, castling="", en_passant="-"):
    castling = "".join(f for f in "KQkq" if f in castling and f in possible_castling(grid)) or "-"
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
    en_passant = en_passant_square(grid, turn, en_passant)
    return f"{'/'.join(ranks)} {turn} {castling} {en_passant} 0 1"


def is_valid_fen(fen):
    try:
        valid = chess.Board(fen).is_valid()
        return valid, "OK" if valid else "Invalid chess position"
    except Exception as error:
        return False, f"Invalid FEN: {error}"


def lichess_url(fen):
    return LICHESS_URL + fen.replace(" ", "_")
