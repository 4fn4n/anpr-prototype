"""Detection overlays and image encoding."""

import base64

import cv2
import numpy as np

from .pipeline import VehicleResult

VEHICLE_COLOR = (0, 165, 255)
PLATE_COLOR = (0, 200, 0)


def annotate(image: np.ndarray, results: list[VehicleResult]) -> np.ndarray:
    """Return a copy of the BGR image with vehicle and plate boxes drawn."""
    output = image.copy()
    for result in results:
        left, top, right, bottom = result.box
        label = f"{result.vehicle_type} {result.type_confidence:.2f}"
        cv2.rectangle(output, (left, top), (right, bottom), VEHICLE_COLOR, 2)
        cv2.putText(
            output,
            label,
            (left, max(20, top - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            VEHICLE_COLOR,
            2,
            cv2.LINE_AA,
        )
        if result.plate is not None:
            pl, pt, pr, pb = result.plate.box
            plate_label = result.plate.normalized_text or "plate"
            cv2.rectangle(output, (pl, pt), (pr, pb), PLATE_COLOR, 2)
            cv2.putText(
                output,
                plate_label,
                (pl, max(20, pt - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                PLATE_COLOR,
                2,
                cv2.LINE_AA,
            )
    return output


def encode_data_uri(image: np.ndarray, quality: int = 85) -> str:
    """Encode a BGR image as a base64 JPEG data URI."""
    ok, buffer = cv2.imencode(
        ".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality]
    )
    if not ok:
        raise ValueError("Could not encode image.")
    payload = base64.b64encode(buffer.tobytes()).decode("ascii")
    return f"data:image/jpeg;base64,{payload}"
