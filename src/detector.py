"""ONNX-based license plate detection."""

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort


@dataclass(frozen=True)
class PlateDetection:
    """A detected plate and its image crop."""

    box: tuple[int, int, int, int]
    confidence: float
    crop: np.ndarray


class LicensePlateDetector:
    """Detect license plates with an ONNX model via ONNX Runtime."""

    INPUT_SIZE = (640, 640)

    def __init__(
        self,
        weights_path: str | Path,
        confidence_threshold: float = 0.05,
        max_detections: int = 5,
    ) -> None:
        if not 0.0 <= confidence_threshold <= 1.0:
            raise ValueError("confidence_threshold must be between 0 and 1.")
        if max_detections < 1:
            raise ValueError("max_detections must be at least 1.")

        weights = Path(weights_path).expanduser()
        if not weights.is_file():
            raise FileNotFoundError(
                f"ONNX detector not found: {weights}. "
                "Set ANPR_MODEL_PATH or provide a model path."
            )

        try:
            self.session = ort.InferenceSession(
                str(weights), providers=["CPUExecutionProvider"]
            )
        except Exception as error:
            raise ValueError(f"Could not load ONNX detector: {weights}. {error}") from error

        self.confidence_threshold = confidence_threshold
        self.max_detections = max_detections

    def detect(self, image: np.ndarray) -> list[PlateDetection]:
        """Return detected plate boxes and their crops from a BGR image."""
        if image is None or image.ndim != 3 or image.shape[2] != 3:
            raise ValueError("Expected a non-empty three-channel BGR image.")

        height, width = image.shape[:2]
        if height == 0 or width == 0:
            raise ValueError("Expected a non-empty three-channel BGR image.")

        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, self.INPUT_SIZE, interpolation=cv2.INTER_LINEAR)
        pixel_values = resized.astype(np.float32) / 255.0
        pixel_values = np.transpose(pixel_values, (2, 0, 1))[None]

        logits, boxes = self.session.run(None, {"pixel_values": pixel_values})
        scores = 1.0 / (1.0 + np.exp(-logits[0, :, 0]))

        detections: list[PlateDetection] = []
        for index in np.argsort(scores)[::-1]:
            score = float(scores[index])
            if score < self.confidence_threshold:
                break
            if len(detections) >= self.max_detections:
                break

            cx, cy, box_width, box_height = (float(v) for v in boxes[0, index])
            left = max(0, min(width, round((cx - box_width / 2) * width)))
            top = max(0, min(height, round((cy - box_height / 2) * height)))
            right = max(0, min(width, round((cx + box_width / 2) * width)))
            bottom = max(0, min(height, round((cy + box_height / 2) * height)))
            if left >= right or top >= bottom:
                continue

            detections.append(
                PlateDetection(
                    box=(left, top, right, bottom),
                    confidence=score,
                    crop=image[top:bottom, left:right].copy(),
                )
            )

        return detections
