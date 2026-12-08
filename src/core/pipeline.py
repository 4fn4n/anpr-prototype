"""Vehicle-first processing pipeline with optional plate and LLM details."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .llm import OllamaVehicleDescriber, VehicleDetails
from .ocr import PlateTextRecognizer
from .plate_detector import LicensePlateDetector
from .vehicle_detector import VehicleDetector

PLATE_MARGIN = 40


@dataclass(frozen=True)
class PlateResult:
    """Detection and OCR output for one plate."""

    box: tuple[int, int, int, int]
    detection_confidence: float
    text: str
    normalized_text: str
    ocr_confidence: float


@dataclass(frozen=True)
class VehicleResult:
    """One detected vehicle with optional details and plate."""

    box: tuple[int, int, int, int]
    vehicle_type: str
    type_confidence: float
    crop: np.ndarray
    details: VehicleDetails | None
    plate: PlateResult | None


def _plate_inside(
    plate: tuple[int, int, int, int],
    vehicle: tuple[int, int, int, int],
    margin: int = PLATE_MARGIN,
) -> bool:
    left, top, right, bottom = plate
    vl, vt, vr, vb = vehicle
    return (
        left >= vl - margin
        and top >= vt - margin
        and right <= vr + margin
        and bottom <= vb + margin
    )


class VehiclePipeline:
    """Detect vehicles, then attach LLM details and an optional plate."""

    def __init__(
        self,
        vehicle_weights_path: str | Path,
        plate_weights_path: str | Path | None = None,
        dilation_kernel: int = 0,
        describer: OllamaVehicleDescriber | None = None,
        vehicle_confidence_threshold: float = 0.3,
        secondary_vehicle_weights_path: str | Path | None = None,
        vehicle_mode: str = "long",
    ) -> None:
        self.vehicle_detector = VehicleDetector(
            vehicle_weights_path,
            vehicle_confidence_threshold,
            mode=vehicle_mode,
            secondary_weights=secondary_vehicle_weights_path,
        )
        self.plate_detector = (
            LicensePlateDetector(plate_weights_path)
            if plate_weights_path is not None
            else None
        )
        self.recognizer = PlateTextRecognizer(dilation_kernel)
        self.describer = describer

    def process(
        self, image: np.ndarray, mode: str | None = None
    ) -> list[VehicleResult]:
        """Return one result per vehicle, with plate and details when found."""
        vehicles = self.vehicle_detector.detect(image, mode=mode)
        plate_detections = (
            self.plate_detector.detect(image) if self.plate_detector is not None else []
        )
        plate_by_vehicle = self._assign_plates(vehicles, plate_detections)

        results: list[VehicleResult] = []
        for index, vehicle in enumerate(vehicles):
            detection = plate_by_vehicle.get(index)
            plate = self._to_plate_result(detection) if detection else None
            details = (
                self.describer.describe(vehicle.crop)
                if self.describer is not None
                else None
            )
            results.append(
                VehicleResult(
                    box=vehicle.box,
                    vehicle_type=vehicle.label,
                    type_confidence=vehicle.confidence,
                    crop=vehicle.crop,
                    details=details,
                    plate=plate,
                )
            )
        return results

    @staticmethod
    def _assign_plates(vehicles, detections) -> dict[int, object]:
        assigned: dict[int, object] = {}
        for detection in detections:
            owners = [
                index
                for index, vehicle in enumerate(vehicles)
                if _plate_inside(detection.box, vehicle.box)
            ]
            if not owners:
                continue
            owner = min(
                owners,
                key=lambda i: (vehicles[i].box[2] - vehicles[i].box[0])
                * (vehicles[i].box[3] - vehicles[i].box[1]),
            )
            current = assigned.get(owner)
            if current is None or detection.confidence > current.confidence:
                assigned[owner] = detection
        return assigned

    def _to_plate_result(self, detection) -> PlateResult:
        recognized = self.recognizer.recognize(detection.crop)
        return PlateResult(
            box=detection.box,
            detection_confidence=detection.confidence,
            text=recognized.text,
            normalized_text=recognized.normalized_text,
            ocr_confidence=recognized.confidence,
        )
