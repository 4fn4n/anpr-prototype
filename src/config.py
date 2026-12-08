"""Application configuration from the environment and .env."""

import os
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

ENV_FILE = PROJECT_ROOT / ".env"
if ENV_FILE.is_file():
    for line in ENV_FILE.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


@dataclass(frozen=True)
class Settings:
    """Runtime configuration resolved once at import."""

    model_path: str
    vehicle_model_path: str
    secondary_vehicle_model_path: str
    vehicle_mode: str
    dilation_kernel: int
    llm_enabled: bool
    llm_model: str
    llm_url: str
    vehicle_confidence: float


settings = Settings(
    model_path=os.environ.get(
        "ANPR_MODEL_PATH", str(PROJECT_ROOT / "models" / "yolox_plates_s.onnx")
    ),
    vehicle_model_path=os.environ.get(
        "ANPR_VEHICLE_MODEL_PATH", str(PROJECT_ROOT / "models" / "vehicle_detector.onnx")
    ),
    secondary_vehicle_model_path=os.environ.get(
        "ANPR_SECONDARY_VEHICLE_MODEL_PATH",
        str(PROJECT_ROOT / "models" / "vehicle_detector_coco.onnx"),
    ),
    vehicle_mode=os.environ.get("ANPR_VEHICLE_MODE", "long"),
    dilation_kernel=int(os.environ.get("ANPR_DILATION_KERNEL", "0")),
    llm_enabled=os.environ.get("ANPR_LLM_ENABLED", "0") == "1",
    llm_model=os.environ.get("ANPR_LLM_MODEL", "qwen2.5vl:7b"),
    llm_url=os.environ.get("ANPR_LLM_URL", "http://localhost:11434"),
    vehicle_confidence=float(os.environ.get("ANPR_VEHICLE_CONFIDENCE", "0.3")),
)
