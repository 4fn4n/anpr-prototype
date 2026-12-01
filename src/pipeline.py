"""Detection-to-OCR processing pipeline."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.detector import LicensePlateDetector
from src.ocr import PlateTextRecognizer


@dataclass(frozen=True)
class PlateResult:
    """Detection and OCR output for one plate."""

    box: tuple[int, int, int, int]
    detection_confidence: float
    text: str
    normalized_text: str
    ocr_confidence: float


class ANPRPipeline:
    """Run plate detection and OCR on a BGR image."""

    def __init__(
        self,
        weights_path: str | Path,
        confidence_threshold: float = 0.05,
    ) -> None:
        self.detector = LicensePlateDetector(weights_path, confidence_threshold)
        self.recognizer = PlateTextRecognizer()

    def process(self, image: np.ndarray) -> list[PlateResult]:
        """Detect plates in an image and recognize text in each crop."""
        results: list[PlateResult] = []
        for detection in self.detector.detect(image):
            recognized = self.recognizer.recognize(detection.crop)
            results.append(
                PlateResult(
                    box=detection.box,
                    detection_confidence=detection.confidence,
                    text=recognized.text,
                    normalized_text=recognized.normalized_text,
                    ocr_confidence=recognized.confidence,
                )
            )
        return results
