Vehicle Understanding Backend - Runtime Flow
============================================

This document describes how the FastAPI service starts and how one image
request moves through the pipeline.

1. Components
-------------

| File | Role |
| --- | --- |
| `src/main.py` | FastAPI app factory and lifespan |
| `src/config.py` | Settings from environment and `.env` |
| `src/schemas.py` | Pydantic request/response models |
| `src/api/routes.py` | `/health` and `/analyze` endpoints, pipeline state |
| `src/core/vehicle_detector.py` | COCO YOLOX-S vehicle detection (entry point) |
| `src/core/plate_detector.py` | Optional YOLOX-S license-plate detection |
| `src/core/yolox.py` | Shared YOLOX preprocessing/decoding helpers |
| `src/core/ocr.py` | Plate crop preprocessing and PaddleOCR recognition |
| `src/core/llm.py` | Optional Ollama vision client for vehicle details |
| `src/core/pipeline.py` | Vehicle-first pipeline combining the above |
| `src/core/annotation.py` | Draw boxes and encode images for `/analyze-test` |
| `src/core/color.py` | HSV dominant-colour estimation |
| `models/vehicle_detector.onnx` | COCO YOLOX-S vehicle weights (Apache-2.0) |
| `models/yolox_plates_s.onnx` | Optional plate detector weights (Apache-2.0) |
| `~/.paddleocr/` | PaddleOCR models, downloaded on first use |

2. Startup flow
---------------

1. `.env` is loaded, then config is read from environment variables:
   - `ANPR_VEHICLE_MODEL_PATH`, `ANPR_MODEL_PATH` (empty disables plates)
   - `ANPR_DILATION_KERNEL`, `ANPR_VEHICLE_CONFIDENCE`
   - `ANPR_LLM_ENABLED`, `ANPR_LLM_MODEL`, `ANPR_LLM_URL`
2. `uvicorn src.main:app` runs the FastAPI `lifespan` handler, which calls
   `routes.initialise()`:
   - Creates a `threading.Lock`.
   - Builds the `VehiclePipeline` (loads ONNX sessions and PaddleOCR).
   - If a model is missing, stores the error instead of crashing; `/health`
     and `/analyze` report it.
   On shutdown, `routes.shutdown()` clears the state.
3. The service listens on the given host/port (default in the docs: 8000).

3. Analyze flow
---------------

1. **Request.** `POST /analyze` with a multipart `file` field (`UploadFile`).
2. **Read and decode.** Bytes are decoded with `cv2.imdecode(..., IMREAD_COLOR)`
   into a BGR `uint8` array. Grayscale and RGBA files become 3-channel BGR.
3. **Validate.** Empty upload or undecodable image -> `400`. Pipeline not
   ready -> `503` with the startup error.
4. **Serialize.** The endpoint takes the lock so concurrent requests cannot
   share the non-thread-safe ONNX/PaddleOCR state.
5. **Detect vehicles.** `VehicleDetector.detect()` finds cars, buses, trucks,
   and motorcycles.
6. **Detect plates (optional).** One full-image plate pass; each candidate is
   assigned to the vehicle whose box (plus 40 px margin) contains it. The
   best plate per vehicle is OCR'd.
7. **Colour.** `dominant_color()` converts the centre of each vehicle crop to
   HSV, weights hue by saturation, and returns a colour name (falling back to
   black/white/gray when the crop is mostly unsaturated).
8. **Get details (optional).** Each vehicle crop is sent to Ollama as base64
   JPEG with a strict JSON prompt. Failures return `None`.
9. **Respond.** Results are mapped to Pydantic models and returned as JSON:
   `{"count": N, "vehicles": [{box, vehicle_type, type_confidence, color, details?, plate?}]}`.
   `POST /analyze-test` runs the same flow, then draws the boxes with
   `annotate()` and adds `annotated_image` as a base64 JPEG data URI
   (`encode_data_uri`, quality 85).

4. Data formats
---------------

| Stage | Format |
| --- | --- |
| Upload | multipart file (JPEG/PNG/etc.) |
| Decoded image | BGR `uint8` `(H, W, 3)` |
| Vehicle detector input | RGB `float32` `(1,3,640,640)`, `0..255`, letterboxed |
| Vehicle detector output | `output (1,8400,85)` raw YOLOX |
| Plate detector output | `output (1,8400,6)` raw YOLOX |
| OCR input | CLAHE-enhanced grayscale-to-BGR crop, ~160 px high |
| API response | JSON via Pydantic (`VehicleResponse`) |

5. Concurrency and caching
--------------------------

- One pipeline instance is built at startup and reused for every request.
- A single `threading.Lock` serializes inference. Throughput is therefore
  one request at a time per worker process. Scale with multiple uvicorn
  workers only if each loads its own models (memory cost).
- Sync endpoints run in FastAPI's threadpool, so the event loop stays free.

6. Error handling
-----------------

| Condition | Response |
| --- | --- |
| Empty upload | `400 Empty upload.` |
| Undecodable image | `400 Could not decode image.` |
| Model missing at startup | `503` with the stored error |
| Pipeline raises `FileNotFoundError`/`ValueError` | `422` with the message |
| No vehicles detected | `200 {"count": 0, "vehicles": []}` |
| Vehicle with no plate | `plate: null` |

7. Tuning points
----------------

| Setting | Location | Effect |
| --- | --- | --- |
| `ANPR_VEHICLE_CONFIDENCE` | env | Minimum vehicle score (default 0.3) |
| `PLATE_MARGIN=40` | `src/core/pipeline.py` | Padding for plate-to-vehicle matching |
| `ANPR_DILATION_KERNEL` | env | Elliptical dilation after CLAHE |
| `ANPR_LLM_MODEL` | env | Ollama vision model name |
| `timeout=120` | `src/core/llm.py` | Seconds before giving up on Ollama |
