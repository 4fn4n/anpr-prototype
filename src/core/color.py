"""Dominant vehicle colour estimation in HSV."""

import cv2
import numpy as np

HUE_RANGES = (
    (8, 22, "orange"),
    (22, 33, "yellow"),
    (33, 78, "green"),
    (78, 100, "cyan"),
    (100, 130, "blue"),
    (130, 155, "purple"),
    (155, 172, "pink"),
)


def _hue_name(hue: int) -> str:
    if hue < 8 or hue >= 172:
        return "red"
    for low, high, name in HUE_RANGES:
        if low <= hue < high:
            return name
    return "unknown"


def dominant_color(crop: np.ndarray) -> str:
    """Estimate the dominant colour name of a BGR vehicle crop."""
    if crop is None or crop.size == 0:
        return "unknown"

    height, width = crop.shape[:2]
    if height < 8 or width < 8:
        region = crop
    else:
        region = crop[
            height // 10 : height - height // 10,
            width // 10 : width - width // 10,
        ]

    hsv = cv2.cvtColor(region, cv2.COLOR_BGR2HSV)
    hue, sat, val = hsv[..., 0], hsv[..., 1], hsv[..., 2]

    colourful = (sat > 50) & (val > 40)
    if int(colourful.sum()) < max(1, region.shape[0] * region.shape[1] * 3 // 10):
        mean_val = float(val.mean())
        if mean_val < 60:
            return "black"
        if mean_val > 180:
            return "white"
        return "gray"

    weighted = np.bincount(
        hue[colourful].ravel(), weights=sat[colourful].ravel(), minlength=180
    )
    name = _hue_name(int(weighted.argmax()))
    if name == "orange" and float(val[colourful].mean()) < 110:
        return "brown"
    return name
