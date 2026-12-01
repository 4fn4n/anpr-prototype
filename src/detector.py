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


def _box_iou(
    a: tuple[int, int, int, int], b: tuple[int, int, int, int]
) -> float:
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


class LicensePlateDetector:
    """Detect license plates with an ONNX model via ONNX Runtime."""

    INPUT_SIZE = (640, 640)

    def __init__(
        self,
        weights_path: str | Path,
        confidence_threshold: float = 0.05,
        max_detections: int | None = None,
        nms_iou_threshold: float | None = 0.5,
    ) -> None:
        if not 0.0 <= confidence_threshold <= 1.0:
            raise ValueError("confidence_threshold must be between 0 and 1.")
        if max_detections is not None and max_detections < 1:
            raise ValueError("max_detections must be at least 1 when set.")
        if nms_iou_threshold is not None and not 0.0 <= nms_iou_threshold <= 1.0:
            raise ValueError("nms_iou_threshold must be between 0 and 1 when set.")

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
        self.max_detections = max_detections  # None keeps all thresholded candidates.
        self.nms_iou_threshold = nms_iou_threshold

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

        candidates: list[tuple[tuple[int, int, int, int], float]] = []
        for index in np.argsort(scores)[::-1]:
            score = float(scores[index])
            if score < self.confidence_threshold:
                break

            cx, cy, box_width, box_height = (float(v) for v in boxes[0, index])
            left = max(0, min(width, round((cx - box_width / 2) * width)))
            top = max(0, min(height, round((cy - box_height / 2) * height)))
            right = max(0, min(width, round((cx + box_width / 2) * width)))
            bottom = max(0, min(height, round((cy + box_height / 2) * height)))
            if left >= right or top >= bottom:
                continue
            candidates.append(((left, top, right, bottom), score))

        selected: list[tuple[tuple[int, int, int, int], float]] = []
        for box, score in candidates:
            if self.nms_iou_threshold is not None and any(
                _box_iou(box, kept_box) > self.nms_iou_threshold
                for kept_box, _ in selected
            ):
                continue
            selected.append((box, score))
            if (
                self.max_detections is not None
                and len(selected) >= self.max_detections
            ):
                break

        return [
            PlateDetection(
                box=box,
                confidence=score,
                crop=image[box[1]:box[3], box[0]:box[2]].copy(),
            )
            for box, score in selected
        ]
