"""Ollama vision-language client for vehicle detail extraction."""

import base64
import json
from dataclasses import dataclass

import cv2
import numpy as np
import requests

PROMPT = (
    "Analyze this vehicle image. Return JSON only with these keys: "
    "color, make_model, plate_hint, notes, confidence. "
    "Use 'unknown' when unsure. confidence must be a number from 0 to 1. "
    "Do not invent a license plate."
)


@dataclass(frozen=True)
class VehicleDetails:
    """LLM description of a vehicle crop."""

    color: str
    make_model: str
    plate_hint: str
    notes: str
    confidence: float
    source: str = "ollama"


def _text(value: object) -> str:
    return str(value).strip() if value else ""


def _confidence(value: object) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return 0.0
    return min(1.0, max(0.0, number))


class OllamaVehicleDescriber:
    """Describe vehicle crops through a local Ollama vision model."""

    def __init__(
        self,
        model: str = "qwen2.5vl:7b",
        base_url: str = "http://localhost:11434",
        timeout: int = 120,
    ) -> None:
        self.model = model
        self.url = base_url.rstrip("/") + "/api/generate"
        self.timeout = timeout

    def describe(self, crop: np.ndarray) -> VehicleDetails | None:
        """Return structured details, or None if Ollama is unavailable."""
        ok, encoded = cv2.imencode(".jpg", crop)
        if not ok:
            return None
        image = base64.b64encode(encoded.tobytes()).decode("ascii")
        try:
            response = requests.post(
                self.url,
                json={
                    "model": self.model,
                    "prompt": PROMPT,
                    "images": [image],
                    "format": "json",
                    "stream": False,
                },
                timeout=self.timeout,
            )
            response.raise_for_status()
            payload = json.loads(response.json().get("response", ""))
        except (requests.RequestException, ValueError, KeyError, TypeError):
            return None
        if not isinstance(payload, dict):
            return None
        return VehicleDetails(
            color=_text(payload.get("color")) or "unknown",
            make_model=_text(payload.get("make_model")) or "unknown",
            plate_hint=_text(payload.get("plate_hint")),
            notes=_text(payload.get("notes")),
            confidence=_confidence(payload.get("confidence")),
        )
