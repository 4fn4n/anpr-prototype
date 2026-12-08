"""HTTP routes for the vehicle understanding API."""

import threading
from typing import Annotated, Literal

import cv2
import numpy as np
from fastapi import APIRouter, File, HTTPException, Query, UploadFile

from src.config import settings
from src.core.annotation import annotate, encode_data_uri
from src.core.llm import OllamaVehicleDescriber
from src.core.pipeline import VehiclePipeline, VehicleResult
from src.schemas import (
    AnalyzeResponse,
    AnalyzeTestResponse,
    DetailsResponse,
    HealthResponse,
    PlateResponse,
    VehicleResponse,
)

router = APIRouter()
state: dict = {}


def build_pipeline() -> VehiclePipeline:
    describer = (
        OllamaVehicleDescriber(settings.llm_model, settings.llm_url)
        if settings.llm_enabled
        else None
    )
    return VehiclePipeline(
        settings.vehicle_model_path or None,
        plate_weights_path=settings.model_path or None,
        dilation_kernel=settings.dilation_kernel,
        describer=describer,
        vehicle_confidence_threshold=settings.vehicle_confidence,
        secondary_vehicle_weights_path=settings.secondary_vehicle_model_path or None,
        vehicle_mode=settings.vehicle_mode,
    )


def initialise() -> None:
    """Build the shared pipeline once at startup."""
    state["lock"] = threading.Lock()
    try:
        state["pipeline"] = build_pipeline()
        state["error"] = None
    except (FileNotFoundError, ValueError) as error:
        state["pipeline"] = None
        state["error"] = str(error)


def shutdown() -> None:
    """Drop the pipeline and its lock."""
    state.clear()


@router.get("/", include_in_schema=False)
def root() -> dict[str, str]:
    return {"name": "Vehicle Understanding API", "docs": "/docs"}


@router.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(
        status="ok" if state.get("pipeline") else "error",
        llm_enabled=settings.llm_enabled,
        plate_enabled=bool(settings.model_path),
        error=state.get("error"),
    )


def _run_pipeline(
    file: UploadFile, mode: str | None = None
) -> tuple[np.ndarray, list[VehicleResult]]:
    data = file.file.read()
    if not data:
        raise HTTPException(status_code=400, detail="Empty upload.")
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise HTTPException(status_code=400, detail="Could not decode image.")

    pipeline = state.get("pipeline")
    if pipeline is None:
        raise HTTPException(
            status_code=503,
            detail=state.get("error") or "Pipeline is not ready.",
        )

    try:
        with state["lock"]:
            results = pipeline.process(image, mode=mode)
    except (FileNotFoundError, ValueError) as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    return image, results


@router.post("/analyze", response_model=AnalyzeResponse)
def analyze(
    file: Annotated[UploadFile, File()],
    mode: Annotated[
        Literal["long", "close", "ensemble"] | None,
        Query(description="Vehicle detector mode for this call."),
    ] = None,
) -> AnalyzeResponse:
    _, results = _run_pipeline(file, mode)
    vehicles = [_to_response(result) for result in results]
    return AnalyzeResponse(count=len(vehicles), vehicles=vehicles)


@router.post("/analyze-test", response_model=AnalyzeTestResponse)
def analyze_test(
    file: Annotated[UploadFile, File()],
    mode: Annotated[
        Literal["long", "close", "ensemble"] | None,
        Query(description="Vehicle detector mode for this call."),
    ] = None,
) -> AnalyzeTestResponse:
    image, results = _run_pipeline(file, mode)
    vehicles = [_to_response(result) for result in results]
    annotated = annotate(image, results)
    return AnalyzeTestResponse(
        count=len(vehicles),
        vehicles=vehicles,
        annotated_image=encode_data_uri(annotated),
    )


def _to_response(result: VehicleResult) -> VehicleResponse:
    return VehicleResponse(
        box=list(result.box),
        vehicle_type=result.vehicle_type,
        type_confidence=round(result.type_confidence, 4),
        details=(
            DetailsResponse(
                color=result.details.color,
                make_model=result.details.make_model,
                plate_hint=result.details.plate_hint,
                notes=result.details.notes,
                confidence=round(result.details.confidence, 4),
                source=result.details.source,
            )
            if result.details
            else None
        ),
        plate=(
            PlateResponse(
                box=list(result.plate.box),
                detection_confidence=round(result.plate.detection_confidence, 4),
                text=result.plate.text,
                normalized_text=result.plate.normalized_text,
                ocr_confidence=round(result.plate.ocr_confidence, 4),
            )
            if result.plate
            else None
        ),
    )
