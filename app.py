"""Local Gradio demo for the ANPR prototype."""

import html
import os
from functools import lru_cache
from pathlib import Path

import cv2
import gradio as gr
import numpy as np

from src.pipeline import ANPRPipeline

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL_PATH = os.environ.get(
    "ANPR_MODEL_PATH", str(PROJECT_ROOT / "models" / "license-plate.onnx")
)

CSS = """
:root{--ink:#f3f4f6;--muted:#9ca3af;--line:#374151;--red:#ff6b6b;--bg:#1f2937;--page:#0b0f19}
.gradio-container{background:var(--page)!important;color-scheme:dark;font-family:Roboto,-apple-system,"Segoe UI",Helvetica,Arial,sans-serif!important;color:var(--ink);max-width:900px!important;margin:0 auto!important;padding:0 12px 32px!important}
.banner-wrap{max-width:820px;margin:0 auto}
.banner{display:block;width:100%;background:linear-gradient(100deg,#7f1d1d,#b91c1c);color:#fff;padding:34px 40px;box-sizing:border-box}
.banner-title{font-size:26px;line-height:1.25;font-weight:700}
.banner-sub{font-size:15px;opacity:.92;margin-top:6px}
#page{max-width:820px;margin:0 auto;background:var(--bg)}
#main{padding:28px 40px 36px}
#main h1{font-size:26px;line-height:1.25;margin:0 0 20px;font-weight:700}
#main h2{font-size:18px;margin:0 0 8px;font-weight:700}
.intro{margin:0 0 8px}
.top{display:grid!important;grid-template-columns:1fr 240px!important;gap:36px!important;align-items:start!important}
ul,ol{margin:0 0 6px;padding-left:20px}
li{margin-bottom:5px}
.eg{color:var(--muted);font-style:italic;list-style:none;margin-left:-20px;padding-left:0}
.step{margin-bottom:22px}
.qr h3{font-size:17px;line-height:1.3;margin:0 0 10px;font-weight:700}
.qr h3 span{color:var(--red)}
.qr h4{font-size:15px;margin:0 0 3px;font-weight:700}
.qr p{font-size:13.5px;margin:0 0 12px}
.lbl{font-size:12.5px;color:var(--muted);margin:0}
.val{font-weight:700;margin:0 0 8px;word-break:break-all;user-select:all}
hr{border:0;border-top:1px solid var(--line);margin:24px 0;width:100%}
.help{font-weight:700;margin:0 0 4px}
.sup{font-size:13.5px;margin:0}
.muted{color:var(--muted);font-size:13.5px}
.plate-card{margin-bottom:20px}
.plate-card h4{font-size:15px;margin:0 0 8px;font-weight:700}
.plate-card h4 span{color:var(--red)}
.analyze-btn{background:#dc2626!important;border-color:#dc2626!important;color:#fff!important}
.results-row{align-items:start!important}
@media(max-width:700px){.top{grid-template-columns:1fr!important}.qr{order:-1}#main{padding:22px 20px 28px}.banner{padding:24px 20px}}
"""

DARK_MODE_JS = """
() => {
  document.body.classList.add('dark');
  document.documentElement.style.colorScheme = 'dark';
}
"""

BANNER_HTML = """
<div class="banner">
  <div class="banner-title">Hi! Reading license plates is easy.</div>
  <div class="banner-sub">ANPR Prototype &middot; ONNX detection + PaddleOCR recognition</div>
</div>
"""

INTRO_HTML = """
<h1>ANPR Prototype</h1>
<p class="intro">Upload an image and run plate detection followed by OCR. Provide a compatible ONNX license-plate detector.</p>
"""

STEP_ONE_HTML = """
<section class="step">
  <h2>Step 1: Prepare your image</h2>
  <ul>
    <li>Upload a clear photo containing one or more license plates.</li>
    <li>Enter the path to your ONNX license-plate detector.</li>
    <li>Click <strong>Analyze</strong> to detect plates and read their text.</li>
    <li class="eg">Tip: well-lit, front-facing plates give the best OCR results.</li>
  </ul>
</section>
"""

SIDEBAR_HTML = """
<div class="qr">
  <h3>How it <span>works</span></h3>
  <h4>Detection</h4>
  <p>The ONNX detector finds each plate and crops it from the image.</p>
  <h4>Recognition</h4>
  <p>PaddleOCR reads the characters and normalizes them to uppercase.</p>
  <p class="lbl">Default model path</p>
  <p class="val">models/license-plate.onnx</p>
</div>
"""

RESULTS_HEADING_HTML = """
<h2>Step 2: Review the results</h2>
<p class="muted">Detected plates, recognized text, and confidence scores appear below.</p>
"""

HELP_HTML = """
<p class="help">Need a detector model?</p>
<p class="sup">Use an ONNX model trained to detect license plates, then set <strong>ANPR_MODEL_PATH</strong> or paste its path above. A generic pretrained object detector will not work.</p>
"""

INITIAL_RESULTS_HTML = '<p class="muted">No analysis has been run yet.</p>'


@lru_cache(maxsize=2)
def get_pipeline(weights_path: str) -> ANPRPipeline:
    return ANPRPipeline(weights_path)


def format_results(rows: list[dict[str, object]]) -> str:
    if not rows:
        return '<p class="muted">No plates were detected in this image.</p>'
    parts = []
    for index, row in enumerate(rows, 1):
        plate = html.escape(str(row["plate"] or "—"))
        raw = html.escape(str(row["raw_text"] or "—"))
        parts.append(
            '<div class="plate-card">'
            f'<h4>Plate {index}: <span>{plate}</span></h4>'
            f'<p class="lbl">Raw text</p><p class="val">{raw}</p>'
            f'<p class="lbl">Detection confidence</p><p class="val">{row["detection_confidence"]}</p>'
            f'<p class="lbl">OCR confidence</p><p class="val">{row["ocr_confidence"]}</p>'
            f'<p class="lbl">Bounding box (xyxy)</p><p class="val">{row["box_xyxy"]}</p>'
            '</div>'
        )
    return "".join(parts)


def analyze_image(
    image: np.ndarray | None, weights_path: str
) -> tuple[np.ndarray | None, str]:
    if image is None:
        raise gr.Error("Upload an image to analyze.")
    if not weights_path.strip():
        raise gr.Error("Enter the path to your ONNX license-plate detector.")

    model_path = Path(weights_path.strip()).expanduser()
    if not model_path.is_absolute():
        model_path = PROJECT_ROOT / model_path
    model_path = model_path.resolve()

    try:
        pipeline = get_pipeline(str(model_path))
        image_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        results = pipeline.process(image_bgr)
    except (FileNotFoundError, ValueError) as error:
        raise gr.Error(str(error)) from error

    for result in results:
        left, top, right, bottom = result.box
        label = result.normalized_text or "plate"
        cv2.rectangle(image_bgr, (left, top), (right, bottom), (0, 200, 0), 2)
        cv2.putText(
            image_bgr,
            label,
            (left, max(20, top - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 200, 0),
            2,
            cv2.LINE_AA,
        )

    rows = [
        {
            "plate": result.normalized_text,
            "raw_text": result.text,
            "detection_confidence": round(result.detection_confidence, 3),
            "ocr_confidence": round(result.ocr_confidence, 3),
            "box_xyxy": list(result.box),
        }
        for result in results
    ]
    return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB), format_results(rows)


with gr.Blocks(css=CSS, js=DARK_MODE_JS, title="ANPR Prototype", analytics_enabled=False) as demo:
    gr.HTML(BANNER_HTML, elem_classes=["banner-wrap"])

    with gr.Column(elem_id="page"), gr.Column(elem_id="main"):
        gr.HTML(INTRO_HTML)

        with gr.Row(elem_classes=["top"]):
            with gr.Column(elem_classes=["left-col"]):
                gr.HTML(STEP_ONE_HTML)
                image_input = gr.Image(label="Input image", type="numpy")
                weights_input = gr.Textbox(
                    label="Detector model path (.onnx)",
                    value=DEFAULT_MODEL_PATH,
                    placeholder="models/license-plate.onnx",
                )
                analyze_button = gr.Button(
                    "Analyze", variant="primary", elem_classes=["analyze-btn"]
                )

            with gr.Column(elem_classes=["qr"]):
                gr.HTML(SIDEBAR_HTML)

        gr.HTML("<hr>")
        gr.HTML(RESULTS_HEADING_HTML)

        with gr.Row(elem_classes=["results-row"]):
            image_output = gr.Image(label="Annotated image", type="numpy")
            results_output = gr.HTML(value=INITIAL_RESULTS_HTML)

        gr.HTML("<hr>")
        gr.HTML(HELP_HTML)

        analyze_button.click(
            analyze_image,
            inputs=[image_input, weights_input],
            outputs=[image_output, results_output],
        )


if __name__ == "__main__":
    demo.launch()
