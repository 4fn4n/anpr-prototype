"""YOLOX ONNX-based license plate detection."""

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from .yolox import box_iou, letterbox, make_grids


@dataclass(frozen=True)
class PlateDetection:
    """A detected plate and its image crop."""

    box: tuple[int, int, int, int]
    confidence: float
    crop: np.ndarray


class LicensePlateDetector:
    """Detect license plates with a YOLOX ONNX model via ONNX Runtime."""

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
        if nms_iou_threshold is not None and not (0.0 <= nms_iou_threshold <= 1.0):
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
            raise ValueError(
                f"Could not load ONNX detector: {weights}. {error}"
            ) from error

        self.input_name = self.session.get_inputs()[0].name
        self.grids, self.expanded_strides = make_grids(self.INPUT_SIZE[0])
        self.confidence_threshold = confidence_threshold
        self.max_detections = max_detections
        self.nms_iou_threshold = nms_iou_threshold

    def detect(self, image: np.ndarray) -> list[PlateDetection]:
        """Return detected plate boxes and their crops from a BGR image."""
        if (
            image is None
            or image.ndim != 3
            or image.shape[2] != 3
            or min(image.shape[:2]) == 0
        ):
            raise ValueError("Expected a non-empty three-channel BGR image.")
        height, width = image.shape[:2]

        canvas, scale, pad_x, pad_y = letterbox(image, self.INPUT_SIZE[0])
        rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
        tensor = np.transpose(rgb.astype(np.float32), (2, 0, 1))[None]
        output = self.session.run(None, {self.input_name: tensor})[0][0]

        centers = (output[:, :2] + self.grids[0]) * self.expanded_strides[0]
        sizes = np.exp(output[:, 2:4]) * self.expanded_strides[0]
        scores = output[:, 4] * output[:, 5]

        candidates: list[tuple[tuple[int, int, int, int], float]] = []
        for index in np.argsort(scores)[::-1]:
            score = float(scores[index])
            if score < self.confidence_threshold:
                break
            cx, cy = centers[index]
            box_w, box_h = sizes[index]
            box = (
                max(0, min(width, round((cx - box_w / 2 - pad_x) / scale))),
                max(0, min(height, round((cy - box_h / 2 - pad_y) / scale))),
                max(0, min(width, round((cx + box_w / 2 - pad_x) / scale))),
                max(0, min(height, round((cy + box_h / 2 - pad_y) / scale))),
            )
            if box[0] >= box[2] or box[1] >= box[3]:
                continue
            candidates.append((box, score))

        selected: list[tuple[tuple[int, int, int, int], float]] = []
        for box, score in candidates:
            if self.nms_iou_threshold is not None and any(
                box_iou(box, kept_box) > self.nms_iou_threshold
                for kept_box, _ in selected
            ):
                continue
            selected.append((box, score))
            if (
                self.max_detections is not None
                and len(selected) >= self.max_detections
            ):
                break

        detections: list[PlateDetection] = []
        for box, score in selected:
            left, top, right, bottom = box
            detections.append(
                PlateDetection(
                    box=box,
                    confidence=score,
                    crop=image[top:bottom, left:right].copy(),
                )
            )
        return detections
