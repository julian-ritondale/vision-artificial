import cv2
import numpy as np

from config import BOARD_SIZE, SQUARE


def _project(points, H_inv):
    points = np.asarray(points, dtype=np.float32).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(points, H_inv).reshape(-1, 2)


def draw_result(img_bgr, corners, H, grid):
    result = img_bgr.copy()
    H_inv = np.linalg.inv(H)
    for point in corners:
        cv2.circle(result, tuple(np.round(point).astype(int)), 7, (0, 0, 255), -1)
    lines = []
    for value in range(9):
        coord = value * SQUARE
        lines.extend([[(coord, 0), (coord, BOARD_SIZE)], [(0, coord), (BOARD_SIZE, coord)]])
    photo_lines = _project([point for line in lines for point in line], H_inv)
    for index in range(0, len(photo_lines), 2):
        start, end = np.round(photo_lines[index:index + 2]).astype(int)
        cv2.line(result, tuple(start), tuple(end), (0, 255, 0), 2, cv2.LINE_AA)
    for (row, col), letter in grid.items():
        center = _project([[(col + 0.5) * SQUARE, (row + 0.5) * SQUARE]], H_inv)[0]
        x, y = np.round(center).astype(int)
        cv2.putText(result, letter, (x - 12, y + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2, cv2.LINE_AA)
    return cv2.cvtColor(result, cv2.COLOR_BGR2RGB)
