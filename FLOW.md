ANPR Prototype - Runtime Flow
=============================

This document describes how the app starts, how a single image moves through
detection and OCR, and what is cached between requests.

1. Components
-------------

| File | Role |
| --- | --- |
| `app.py` | Gradio UI, request validation, annotation, result rendering |
| `src/detector.py` | ONNX Runtime license-plate detection |
| `src/ocr.py` | Plate crop preprocessing and PaddleOCR recognition |
| `src/pipeline.py` | Glues detection to OCR |
| `models/license-plate.onnx` | Plate detector weights (downloaded, not committed) |
| `~/.paddleocr/` | PaddleOCR detection/recognition/classification models (downloaded on first use) |

2. Startup flow
---------------

1. `python app.py` runs `app.py:207` (`demo.launch()`).
2. Module import builds the CSS, HTML strings, and `DEFAULT_MODEL_PATH`.
   `ANPR_MODEL_PATH` overrides the default `models/license-plate.onnx`.
3. `with gr.Blocks(...)` at `app.py:172` creates the UI: image input, Analyze
   button, annotated image output, and HTML result area.
4. The Analyze button is wired to `analyze_image` (`app.py:133`) with
   `[image_input]` as input and `[image_output, results_output]` as outputs.
5. Gradio serves the app on `http://127.0.0.1:7860`. No model is loaded yet:
   the detector and OCR engine are created lazily on the first Analyze click.

3. Analyze flow
---------------

1. **Receive input.** Gradio passes the uploaded image as an RGB NumPy array
   (`type="numpy"`) to `analyze_image`.
2. **Validate.** `app.py:133` raises `gr.Error` if the image is missing.
3. **Get pipeline.** `get_pipeline()` (`app.py:109`) is an `lru_cache` of size
   1 keyed by `DEFAULT_MODEL_PATH`. The first call constructs `ANPRPipeline`
   (`src/pipeline.py:23`), which constructs:
   - `LicensePlateDetector` (`src/detector.py:20`): loads the `.onnx` file with
     `onnxruntime.InferenceSession` on `CPUExecutionProvider`.
   - `PlateTextRecognizer` (`src/ocr.py:39`): constructs `PaddleOCR` with
     `use_angle_cls=True, lang="en"`, downloading model files if needed.
   Later requests reuse the cached pipeline.
4. **Convert color.** The RGB image is converted to BGR with `cv2.cvtColor`
   because the detector and OpenCV drawing code expect BGR.
5. **Detect.** `ANPRPipeline.process()` (`src/pipeline.py:34`) calls
   `LicensePlateDetector.detect()` (`src/detector.py:73`):
   - Validate a non-empty 3-channel BGR image.
   - BGR to RGB, resize to `640x640`, divide by 255, transpose to
     `1x3x640x640` float32.
   - Run ONNX Runtime: outputs `logits [1,300,1]` and `pred_boxes [1,300,4]`.
   - Apply sigmoid to logits for confidence scores, sort descending, and keep
     every score >= `0.05`; there is no fixed detection cap.
   - Decode each normalized `(cx, cy, w, h)` into pixel `(left, top, right,
     bottom)` and clamp to image bounds.
   - Suppress boxes with IoU > `0.5` against a higher-scoring kept box, then
     crop the plate region.
6. **Recognize.** For each crop, `PlateTextRecognizer.recognize()`
   (`src/ocr.py:45`) runs:
   - `preprocess_crop()` (`src/ocr.py:20`): BGR to grayscale, scale so height
     is about 160 px, apply CLAHE contrast enhancement, convert back to BGR.
   - `reader.ocr(processed, cls=True)` returns text lines and confidences.
   - Join line texts, then normalize with `re.sub(r"[^A-Z0-9]", "", text.upper())`.
   - Confidence is the mean of the recognized line confidences (0.0 if none).
7. **Collect results.** Each plate becomes a `PlateResult` containing the box,
   detection confidence, raw text, normalized text, and OCR confidence.
8. **Annotate.** Back in `analyze_image`, a green rectangle and the normalized
   plate text are drawn on the BGR image.
9. **Render.** Results are converted to HTML by `format_results()`
   (`app.py:115`), with values escaped via `html.escape`. The image is
   converted back to RGB and returned together with the HTML.
10. **Display.** Gradio updates the annotated-image and results components.

4. Data formats at each stage
-----------------------------

| Stage | Format |
| --- | --- |
| Gradio image input | RGB `uint8` array `(H, W, 3)` |
| After `analyze_image` conversion | BGR `uint8` array |
| ONNX detector input | RGB `float32` `(1, 3, 640, 640)`, scaled `0..1` |
| ONNX detector outputs | `logits (1,300,1)`, `pred_boxes (1,300,4)` normalized `cx,cy,w,h` |
| Plate crop | BGR `uint8` array |
| OCR input | CLAHE-enhanced grayscale-to-BGR crop, height ~160 px |
| OCR output | Raw text, normalized uppercase alphanumeric text, mean confidence |
| Gradio image output | RGB `uint8` array with green bounding boxes |

5. Caching and first run
------------------------

- The pipeline cache (`lru_cache(maxsize=1)`) holds the single pipeline for
  `DEFAULT_MODEL_PATH`.
- Changing `ANPR_MODEL_PATH` requires restarting the app because it is read at
  import time.
- First Analyze click is slow: ONNX model load plus PaddleOCR model download
  into `~/.paddleocr/`. Later clicks reuse loaded models in the same process.
- Restarting the app clears the in-memory cache; downloaded files remain.

6. Error handling
-----------------

| Condition | Behavior |
| --- | --- |
| No uploaded image | `gr.Error("Upload an image to analyze.")` |
| Model file missing | `FileNotFoundError` from the detector, converted to `gr.Error` |
| Unreadable / wrong model | `ValueError` from the detector, converted to `gr.Error` |
| No plates detected | HTML message: "No plates were detected in this image." |
| Plate detected but no text | Normalized text is empty; the annotation label falls back to "plate" |

7. Flow diagram
---------------

```mermaid
sequenceDiagram
    participant U as User
    participant G as Gradio (app.py)
    participant P as ANPRPipeline
    participant D as ONNX detector
    participant O as PaddleOCR

    U->>G: Upload image, click Analyze
    G->>G: Validate input
    G->>P: get_pipeline(DEFAULT_MODEL_PATH) - cached
    P->>D: Load ONNX model (once)
    P->>O: Construct PaddleOCR (once)
    G->>P: process(BGR image)
    P->>D: detect(BGR image)
    D-->>P: PlateDetection[] (boxes + crops)
    loop Each plate crop
        P->>O: recognize(crop)
        O-->>P: PlateText (raw, normalized, confidence)
    end
    P-->>G: PlateResult[]
    G->>G: Draw boxes, build escaped HTML
    G-->>U: Annotated image + results HTML
```

8. Tuning points
----------------

| Setting | Location | Effect |
| --- | --- | --- |
| `confidence_threshold=0.05` | `src/pipeline.py:29`, `src/detector.py:44` | Minimum sigmoid score for a plate box |
| `max_detections=None` | `src/detector.py:45` | No cap; every candidate above the confidence threshold is returned |
| `nms_iou_threshold=0.5` | `src/detector.py:46` | Drop boxes whose IoU with a kept box exceeds this value |
| `INPUT_SIZE=(640,640)` | `src/detector.py:39` | ONNX model input resolution |
| `preprocess_crop` height 160 | `src/ocr.py:29` | OCR crop upscale target |
| `use_angle_cls=True` | `src/ocr.py:43` | Enables PaddleOCR angle classification |
| Pipeline cache size 1 | `app.py:109` | Cached pipelines kept in memory (single fixed model) |
