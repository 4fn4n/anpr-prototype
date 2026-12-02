"""YOLOX ONNX-based vehicle detection for plate-to-vehicle association."""

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from src.detector import _box_iou, _letterbox, _make_grids

VEHICLE_CLASSES = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}


@dataclass(frozen=True)
class VehicleDetection:
    """A detected vehicle and its image crop."""

    box: tuple[int, int, int, int]
    confidence: float
    label: str
    crop: np.ndarray


class VehicleDetector:
    """Detect vehicles with a COCO-trained YOLOX ONNX model."""

    INPUT_SIZE = (640, 640)

    def __init__(
        self,
        weights_path: str | Path,
        confidence_threshold: float = 0.3,
        nms_iou_threshold: float = 0.45,
    ) -> None:
        if not 0.0 <= confidence_threshold <= 1.0:
            raise ValueError("confidence_threshold must be between 0 and 1.")
        if not 0.0 <= nms_iou_threshold <= 1.0:
            raise ValueError("nms_iou_threshold must be between 0 and 1.")

        weights = Path(weights_path).expanduser()
        if not weights.is_file():
            raise FileNotFoundError(f"Vehicle detector not found: {weights}.")

        try:
            self.session = ort.InferenceSession(
                str(weights), providers=["CPUExecutionProvider"]
            )
        except Exception as error:
            raise ValueError(
                f"Could not load vehicle detector: {weights}. {error}"
            ) from error

        self.input_name = self.session.get_inputs()[0].name
        self.grids, self.expanded_strides = _make_grids(self.INPUT_SIZE[0])
        self.confidence_threshold = confidence_threshold
        self.nms_iou_threshold = nms_iou_threshold

    def detect(self, image: np.ndarray) -> list[VehicleDetection]:
        """Return vehicles, their classes, and crops from a BGR image."""
        if (
            image is None
            or image.ndim != 3
            or image.shape[2] != 3
            or min(image.shape[:2]) == 0
        ):
            raise ValueError("Expected a non-empty three-channel BGR image.")
        height, width = image.shape[:2]

        canvas, scale, pad_x, pad_y = _letterbox(image, self.INPUT_SIZE[0])
        rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
        tensor = np.transpose(rgb.astype(np.float32), (2, 0, 1))[None]
        output = self.session.run(None, {self.input_name: tensor})[0][0]

        centers = (output[:, :2] + self.grids[0]) * self.expanded_strides[0]
        sizes = np.exp(output[:, 2:4]) * self.expanded_strides[0]
        class_ids = output[:, 5:].argmax(1)
        scores = output[:, 4] * output[:, 5:][np.arange(len(class_ids)), class_ids]

        candidates: list[tuple[tuple[int, int, int, int], float, str]] = []
        for index in np.argsort(scores)[::-1]:
            score = float(scores[index])
            if score < self.confidence_threshold:
                break
            label = VEHICLE_CLASSES.get(int(class_ids[index]))
            if label is None:
                continue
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
            candidates.append((box, score, label))

        selected: list[tuple[tuple[int, int, int, int], float, str]] = []
        for box, score, label in candidates:
            if any(
                _box_iou(box, kept_box) > self.nms_iou_threshold
                for kept_box, _, _ in selected
            ):
                continue
            selected.append((box, score, label))

        vehicles: list[VehicleDetection] = []
        for box, score, label in selected:
            left, top, right, bottom = box
            vehicles.append(
                VehicleDetection(
                    box=box,
                    confidence=score,
                    label=label,
                    crop=image[top:bottom, left:right].copy(),
                )
            )
        return vehicles
