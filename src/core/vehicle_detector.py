"""YOLOX ONNX-based vehicle detection for plate-to-vehicle association."""

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from .yolox import box_iou, letterbox, make_grids

# MY-VID vehicle classes. The dataset names are placeholders (JKR classes), so
# every class maps to "vehicle" until the mapping is confirmed; class 5 has no
# training instances at all.
VEHICLE_CLASSES = {0: "vehicle", 1: "vehicle", 2: "vehicle", 3: "vehicle", 4: "vehicle", 5: "vehicle"}

# COCO vehicle classes used by the close-range model.
COCO_VEHICLE_CLASSES = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}

SECONDARY_WEIGHTS_NAME = "vehicle_detector_coco.onnx"

MODES = ("long", "close", "ensemble")


@dataclass(frozen=True)
class VehicleDetection:
    """A detected vehicle and its image crop."""

    box: tuple[int, int, int, int]
    confidence: float
    label: str
    crop: np.ndarray


class _OnnxModel:
    """One YOLOX ONNX session with its decode grids and label map."""

    def __init__(
        self,
        weights_path: Path,
        input_size: tuple[int, int],
        class_map: dict[int, str],
        confidence_threshold: float,
    ) -> None:
        try:
            self.session = ort.InferenceSession(
                str(weights_path), providers=["CPUExecutionProvider"]
            )
        except Exception as error:
            raise ValueError(
                f"Could not load vehicle detector: {weights_path}. {error}"
            ) from error
        self.input_name = self.session.get_inputs()[0].name
        self.input_size = input_size
        self.grids, self.expanded_strides = make_grids(input_size[0])
        self.class_map = class_map
        self.confidence_threshold = confidence_threshold

    def candidates(
        self, image: np.ndarray, label_override: str | None = None
    ) -> list[tuple[tuple[int, int, int, int], float, str]]:
        """Return raw (box, score, label) candidates in image coordinates."""
        height, width = image.shape[:2]

        canvas, scale, pad_x, pad_y = letterbox(image, self.input_size[0])
        rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
        tensor = np.transpose(rgb.astype(np.float32), (2, 0, 1))[None]
        output = self.session.run(None, {self.input_name: tensor})[0][0]

        centers = (output[:, :2] + self.grids[0]) * self.expanded_strides[0]
        sizes = np.exp(output[:, 2:4]) * self.expanded_strides[0]
        class_ids = output[:, 5:].argmax(1)
        scores = output[:, 4] * output[:, 5:][np.arange(len(class_ids)), class_ids]

        found: list[tuple[tuple[int, int, int, int], float, str]] = []
        for index in np.argsort(scores)[::-1]:
            score = float(scores[index])
            if score < self.confidence_threshold:
                break
            label = self.class_map.get(int(class_ids[index]))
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
            found.append((box, score, label_override or label))
        return found


class VehicleDetector:
    """Detect vehicles with YOLOX ONNX models.

    Modes: ``long`` (default, MY-VID model for distant CCTV vehicles),
    ``close`` (COCO model for close-ups), or ``ensemble`` (both merged with one
    class-agnostic NMS). The secondary model is the sibling
    ``vehicle_detector_coco.onnx`` by default.
    """

    INPUT_SIZE = (960, 960)
    SECONDARY_INPUT_SIZE = (640, 640)

    def __init__(
        self,
        weights_path: str | Path,
        confidence_threshold: float = 0.3,
        nms_iou_threshold: float = 0.45,
        mode: str = "long",
        secondary_weights: str | Path | None = None,
        secondary_confidence_threshold: float | None = None,
    ) -> None:
        if not 0.0 <= confidence_threshold <= 1.0:
            raise ValueError("confidence_threshold must be between 0 and 1.")
        if not 0.0 <= nms_iou_threshold <= 1.0:
            raise ValueError("nms_iou_threshold must be between 0 and 1.")
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {mode!r}.")

        weights = Path(weights_path).expanduser()
        if not weights.is_file():
            raise FileNotFoundError(f"Vehicle detector not found: {weights}.")

        self.nms_iou_threshold = nms_iou_threshold
        self.primary = _OnnxModel(
            weights, self.INPUT_SIZE, VEHICLE_CLASSES, confidence_threshold
        )

        # Loaded even when the default is off, so calls can toggle it per request.
        secondary = (
            Path(secondary_weights).expanduser()
            if secondary_weights is not None
            else weights.parent / SECONDARY_WEIGHTS_NAME
        )
        self.secondary: _OnnxModel | None = None
        if mode != "long" or secondary.is_file():
            if not secondary.is_file():
                raise FileNotFoundError(
                    f"Secondary vehicle detector not found: {secondary}."
                )
            self.secondary = _OnnxModel(
                secondary,
                self.SECONDARY_INPUT_SIZE,
                COCO_VEHICLE_CLASSES,
                confidence_threshold
                if secondary_confidence_threshold is None
                else secondary_confidence_threshold,
            )
        self.default_mode = mode

    def detect(
        self, image: np.ndarray, mode: str | None = None
    ) -> list[VehicleDetection]:
        """Return vehicles, their classes, and crops from a BGR image."""
        if (
            image is None
            or image.ndim != 3
            or image.shape[2] != 3
            or min(image.shape[:2]) == 0
        ):
            raise ValueError("Expected a non-empty three-channel BGR image.")

        use_mode = self.default_mode if mode is None else mode
        if use_mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {use_mode!r}.")
        if use_mode != "long" and self.secondary is None:
            raise ValueError(
                f"Mode {use_mode!r} requested but no secondary vehicle detector is available."
            )

        if use_mode == "close":
            candidates = self.secondary.candidates(image)
        else:
            override = "vehicle" if use_mode == "ensemble" else None
            candidates = self.primary.candidates(image, label_override=override)
            if use_mode == "ensemble":
                candidates += self.secondary.candidates(image, label_override=override)
                candidates.sort(key=lambda candidate: candidate[1], reverse=True)

        selected: list[tuple[tuple[int, int, int, int], float, str]] = []
        for box, score, label in candidates:
            if any(
                box_iou(box, kept_box) > self.nms_iou_threshold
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
