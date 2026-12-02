Vehicle Understanding Prototype - Runtime Flow
==============================================

This document describes how the app starts, how a single image becomes
vehicle results, and what is cached between requests.

1. Components
-------------

| File | Role |
| --- | --- |
| `app.py` | Gradio UI, request validation, annotation, vehicle-card rendering |
| `src/vehicle_detector.py` | COCO YOLOX-S vehicle detection (entry point) |
| `src/detector.py` | Optional YOLOX-S license-plate detection |
| `src/ocr.py` | Plate crop preprocessing and PaddleOCR recognition |
| `src/llm.py` | Optional Ollama vision client for vehicle details |
| `src/pipeline.py` | Vehicle-first pipeline combining the above |
| `models/vehicle_detector.onnx` | COCO YOLOX-S vehicle weights (Apache-2.0) |
| `models/yolox_plates_s.onnx` | Optional plate detector weights (Apache-2.0) |
| `~/.paddleocr/` | PaddleOCR models, downloaded on first use |

2. Startup flow
---------------

1. `python app.py` starts the Gradio app (`demo.launch()`).
2. Module import builds CSS, HTML strings, and the model paths:
   - `ANPR_VEHICLE_MODEL_PATH` overrides `models/vehicle_detector.onnx`.
   - `ANPR_MODEL_PATH` overrides `models/yolox_plates_s.onnx`; an empty string
     disables plate reading.
   - `ANPR_DILATION_KERNEL` sets the OCR dilation kernel (default 0).
   - `ANPR_LLM_ENABLED=1` enables local LLM details, using `ANPR_LLM_MODEL`
     (default `qwen2.5vl:7b`) and `ANPR_LLM_URL` (default Ollama localhost).
3. Gradio creates the image input, Analyze button, annotated image output, and
   results area. No model is loaded yet.
4. The first Analyze click builds the cached pipeline and loads models.

3. Analyze flow
---------------

1. **Receive input.** Gradio passes an RGB NumPy array to `analyze_image`.
2. **Validate.** A `gr.Error` is raised if the image is missing.
3. **Get pipeline.** `get_pipeline()` is an `lru_cache(maxsize=1)`. It creates
   `VehiclePipeline` with:
   - `VehicleDetector` (YOLOX-S COCO, 640x640).
   - `LicensePlateDetector` only if a plate model path is set.
   - `PlateTextRecognizer` with the configured dilation kernel.
   - `OllamaVehicleDescriber` only if `ANPR_LLM_ENABLED=1`.
4. **Convert color.** RGB to BGR with `cv2.cvtColor`.
5. **Detect vehicles.** `VehicleDetector.detect()` finds cars, buses, trucks,
   and motorcycles. These boxes are the primary results.
6. **Detect plates (optional).** One full-image plate pass produces candidate
   boxes; each is assigned to a vehicle if it lies within that vehicle's box
   plus a 40 px margin. Only the highest-scoring plate per vehicle is kept.
   Each matched crop is OCR'd: grayscale, resize to ~160 px high, CLAHE,
   optional dilation, then `PaddleOCR(use_angle_cls=True, lang="en")`.
7. **Get details (optional).** Each vehicle crop is JPEG-encoded, base64'd,
   and posted to Ollama `/api/generate` with `format: "json"`. The response is
   parsed into `VehicleDetails` (colour, make_model, plate_hint, notes,
   confidence). Any connection/parse failure returns `None` silently.
8. **Collect results.** `VehiclePipeline.process()` returns one
   `VehicleResult` per vehicle: box, type, type confidence, crop, `details?`,
   and `plate?`.
9. **Annotate.** Orange box + type label per vehicle; green box + plate text
   when a plate was read.
10. **Render.** `format_vehicles()` builds escaped HTML cards.
11. **Display.** Gradio updates the image and HTML components.

4. Data formats at each stage
-----------------------------

| Stage | Format |
| --- | --- |
| Gradio image input | RGB `uint8` `(H, W, 3)` |
| After conversion | BGR `uint8` |
| Vehicle detector input | RGB `float32` `(1,3,640,640)`, values `0..255`, letterboxed |
| Vehicle detector output | `output (1,8400,85)` raw YOLOX `(cx,cy,w,h,obj,80 cls)` |
| Plate detector output | `output (1,8400,6)` raw YOLOX `(cx,cy,w,h,obj,cls)` |
| OCR input | CLAHE-enhanced grayscale-to-BGR crop, ~160 px high |
| LLM input | Base64 JPEG of the vehicle crop |
| LLM output | JSON -> `VehicleDetails` |
| Final result | `VehicleResult(type, box, details?, plate?)` |

5. Caching and first run
------------------------

- The pipeline cache holds one pipeline for one combination of model paths,
  dilation kernel, and LLM settings.
- Changing an env var requires restarting the app because values are read at
  import time.
- First Analyze click is slow: ONNX model load plus PaddleOCR download. With
  the LLM enabled, each vehicle also waits for an Ollama response.
- Restarting clears the in-memory cache; downloaded files remain.

6. Error handling
-----------------

| Condition | Behavior |
| --- | --- |
| No uploaded image | `gr.Error("Upload an image to analyze.")` |
| Vehicle model missing | `FileNotFoundError`, converted to `gr.Error` |
| Ollama unreachable / bad JSON | Details omitted; vehicle result still returned |
| No vehicles detected | HTML message: "No vehicles were detected in this image." |
| Vehicle with no plate | `plate=None`; the card still shows vehicle details |

7. Tuning points
----------------

| Setting | Location | Effect |
| --- | --- | --- |
| `vehicle_confidence_threshold=0.3` | `VehiclePipeline` | Minimum score for a vehicle |
| `PLATE_MARGIN=40` | `src/pipeline.py` | Padding for plate-to-vehicle matching |
| `confidence_threshold=0.05` | `LicensePlateDetector` | Minimum plate score |
| `dilation_kernel` | `ANPR_DILATION_KERNEL` | Elliptical dilation after CLAHE |
| `LLM_MODEL` | `ANPR_LLM_MODEL` | Ollama vision model name |
| `LLM_TIMEOUT=120` | `src/llm.py` | Seconds before giving up on Ollama |
