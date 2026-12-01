"""License plate crop preprocessing and PaddleOCR recognition."""

import re
from dataclasses import dataclass

import cv2
import numpy as np
from paddleocr import PaddleOCR


@dataclass(frozen=True)
class PlateText:
    """Raw and normalized text recognized from a plate crop."""

    text: str
    normalized_text: str
    confidence: float


def preprocess_crop(crop: np.ndarray) -> np.ndarray:
    """Improve contrast and scale a BGR plate crop for OCR."""
    if crop is None or crop.ndim != 3 or crop.shape[2] != 3:
        raise ValueError("Expected a non-empty three-channel BGR plate crop.")
    height, width = crop.shape[:2]
    if height == 0 or width == 0:
        raise ValueError("Expected a non-empty three-channel BGR plate crop.")

    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    scale = max(1.0, 160.0 / height)
    resized = cv2.resize(
        gray,
        (max(1, round(width * scale)), max(1, round(height * scale))),
        interpolation=cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA,
    )
    enhanced = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(resized)
    return cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR)


class PlateTextRecognizer:
    """Recognize alphanumeric plate text using the English PaddleOCR model."""

    def __init__(self) -> None:
        self.reader = PaddleOCR(use_angle_cls=True, lang="en", show_log=False)

    def recognize(self, crop: np.ndarray) -> PlateText:
        """Read a plate crop and normalize its text to uppercase alphanumerics."""
        processed = preprocess_crop(crop)
        results = self.reader.ocr(processed, cls=True)
        lines = results[0] if results and results[0] else []

        text_parts: list[str] = []
        confidences: list[float] = []
        for line in lines:
            if not line or len(line) < 2:
                continue
            text, confidence = line[1]
            if text:
                text_parts.append(str(text).strip())
                confidences.append(float(confidence))

        text = " ".join(text_parts)
        normalized = re.sub(r"[^A-Z0-9]", "", text.upper())
        confidence = sum(confidences) / len(confidences) if confidences else 0.0
        return PlateText(
            text=text,
            normalized_text=normalized,
            confidence=confidence,
        )
