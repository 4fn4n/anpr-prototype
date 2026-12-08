"""Pydantic response models for the API."""

from pydantic import BaseModel


class PlateResponse(BaseModel):
    box: list[int]
    detection_confidence: float
    text: str
    normalized_text: str
    ocr_confidence: float


class DetailsResponse(BaseModel):
    color: str
    make_model: str
    plate_hint: str
    notes: str
    confidence: float
    source: str


class VehicleResponse(BaseModel):
    box: list[int]
    vehicle_type: str
    type_confidence: float
    color: str
    details: DetailsResponse | None = None
    plate: PlateResponse | None = None


class AnalyzeResponse(BaseModel):
    count: int
    vehicles: list[VehicleResponse]


class AnalyzeTestResponse(AnalyzeResponse):
    annotated_image: str


class HealthResponse(BaseModel):
    status: str
    llm_enabled: bool
    plate_enabled: bool
    error: str | None = None
