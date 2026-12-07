"""Shared YOLOX ONNX helpers."""

import cv2
import numpy as np

STRIDES = (8, 16, 32)
PAD_COLOR = 114


def box_iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    """Intersection-over-union for two xyxy boxes."""
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    inter_w = max(0, min(ax2, bx2) - max(ax1, bx1))
    inter_h = max(0, min(ay2, by2) - max(ay1, by1))
    inter_area = inter_w * inter_h
    if inter_area == 0:
        return 0.0
    area_a = (ax2 - ax1) * (ay2 - ay1)
    area_b = (bx2 - bx1) * (by2 - by1)
    return inter_area / (area_a + area_b - inter_area)


def make_grids(size: int) -> tuple[np.ndarray, np.ndarray]:
    """Build YOLOX anchor grids and expanded strides for a square input."""
    grids = []
    expanded = []
    for stride in STRIDES:
        cells = size // stride
        x, y = np.meshgrid(np.arange(cells), np.arange(cells))
        grids.append(np.stack((x, y), 2).reshape(1, -1, 2))
        expanded.append(np.full((1, cells * cells, 1), stride))
    return np.concatenate(grids, 1), np.concatenate(expanded, 1)


def letterbox(image: np.ndarray, size: int) -> tuple[np.ndarray, float, int, int]:
    """Resize with aspect ratio preserved and pad to a square canvas."""
    height, width = image.shape[:2]
    scale = min(size / height, size / width)
    new_w = max(1, round(width * scale))
    new_h = max(1, round(height * scale))
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((size, size, 3), PAD_COLOR, dtype=np.uint8)
    pad_x = (size - new_w) // 2
    pad_y = (size - new_h) // 2
    canvas[pad_y:pad_y + new_h, pad_x:pad_x + new_w] = resized
    return canvas, scale, pad_x, pad_y
