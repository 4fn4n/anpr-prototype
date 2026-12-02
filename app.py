"""Local Gradio demo for the vehicle understanding prototype."""

import html
import os
from functools import lru_cache
from pathlib import Path

import cv2
import gradio as gr
import numpy as np

from src.llm import OllamaVehicleDescriber
from src.pipeline import VehiclePipeline, VehicleResult

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL_PATH = os.environ.get(
    "ANPR_MODEL_PATH", str(PROJECT_ROOT / "models" / "yolox_plates_s.onnx")
)
DEFAULT_VEHICLE_MODEL_PATH = os.environ.get(
    "ANPR_VEHICLE_MODEL_PATH", str(PROJECT_ROOT / "models" / "vehicle_detector.onnx")
)
DILATION_KERNEL = int(os.environ.get("ANPR_DILATION_KERNEL", "3"))
LLM_ENABLED = os.environ.get("ANPR_LLM_ENABLED", "0") == "1"
LLM_MODEL = os.environ.get("ANPR_LLM_MODEL", "qwen2.5vl:7b")
LLM_URL = os.environ.get("ANPR_LLM_URL", "http://localhost:11434")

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
.vehicle-card{margin-bottom:20px;border-left:3px solid var(--red);padding-left:14px}
.vehicle-card h4{font-size:15px;margin:0 0 8px;font-weight:700}
.vehicle-card h4 span{color:var(--red)}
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
  <div class="banner-title">Hi! Understanding vehicles is easy.</div>
  <div class="banner-sub">Vehicle Prototype &middot; ONNX detection + optional plate OCR + local LLM details</div>
</div>
"""

INTRO_HTML = """
<h1>Vehicle Understanding</h1>
<p class="intro">Upload an image to find vehicles and gather what is visible: type, colour, model hints, and a plate when one can be read.</p>
"""

STEP_ONE_HTML = """
<section class="step">
  <h2>Step 1: Prepare your image</h2>
  <ul>
    <li>Upload a clear photo containing one or more vehicles.</li>
    <li>Click <strong>Analyze</strong> to describe each vehicle and read any visible plate.</li>
    <li class="eg">Tip: closer, well-lit vehicles give the best details. A plate is optional.</li>
  </ul>
</section>
"""

SIDEBAR_HTML = f"""
<div class="qr">
  <h3>How it <span>works</span></h3>
  <h4>Detection</h4>
  <p>A COCO YOLOX model finds vehicles. Each vehicle becomes a result on its own.</p>
  <h4>Details</h4>
  <p>When enabled, a local Ollama vision model describes colour, model hints, and any visible plate.</p>
  <h4>Plate (optional)</h4>
  <p>PaddleOCR reads a plate only when one is found inside a vehicle box.</p>
  <p class="lbl">Vehicle model</p>
  <p class="val">models/vehicle_detector.onnx</p>
  <p class="lbl">Plate model</p>
  <p class="val">models/yolox_plates_s.onnx</p>
  <p class="lbl">LLM details</p>
  <p class="val">{'on: ' + LLM_MODEL if LLM_ENABLED else 'off (set ANPR_LLM_ENABLED=1)'}</p>
  <p class="lbl">OCR dilation kernel</p>
  <p class="val">{DILATION_KERNEL} (0 = off)</p>
</div>
"""

RESULTS_HEADING_HTML = """
<h2>Step 2: Review the results</h2>
<p class="muted">One card per vehicle, with details and a plate when available.</p>
"""

HELP_HTML = """
<p class="help">Model notes</p>
<p class="sup">Set <strong>ANPR_VEHICLE_MODEL_PATH</strong> for another vehicle detector and <strong>ANPR_MODEL_PATH</strong> for another plate detector. Set <strong>ANPR_MODEL_PATH=""</strong> to skip plate reading entirely. Local LLM details need Ollama running with the model from <strong>ANPR_LLM_MODEL</strong>.</p>
"""

INITIAL_RESULTS_HTML = '<p class="muted">No analysis has been run yet.</p>'


@lru_cache(maxsize=1)
def get_pipeline(
    vehicle_weights_path: str | None,
    plate_weights_path: str | None,
    dilation_kernel: int,
    llm_enabled: bool,
    llm_model: str,
    llm_url: str,
) -> VehiclePipeline:
    describer = OllamaVehicleDescriber(llm_model, llm_url) if llm_enabled else None
    return VehiclePipeline(
        vehicle_weights_path,
        plate_weights_path=plate_weights_path,
        dilation_kernel=dilation_kernel,
        describer=describer,
    )


def _plate_text(result: VehicleResult) -> str:
    if result.plate is None:
        return "—"
    return result.plate.normalized_text or result.plate.text or "—"


def format_vehicles(rows: list[dict[str, object]]) -> str:
    if not rows:
        return '<p class="muted">No vehicles were detected in this image.</p>'

    cards = []
    for index, row in enumerate(rows, 1):
        vtype = html.escape(str(row["type"] or "—"))
        color = html.escape(str(row["color"] or "—"))
        model = html.escape(str(row["model"] or "—"))
        plate = html.escape(str(row["plate"] or "—"))
        notes = html.escape(str(row["notes"] or ""))
        cards.append(
            '<div class="vehicle-card">'
            f'<h4>Vehicle {index}: <span>{vtype}</span></h4>'
            f'<p class="lbl">Colour</p><p class="val">{color}</p>'
            f'<p class="lbl">Make / model hint</p><p class="val">{model}</p>'
            f'<p class="lbl">Plate</p><p class="val">{plate}</p>'
            f'<p class="lbl">Vehicle confidence</p>'
            f'<p class="val">{row["type_confidence"]}</p>'
            f'<p class="lbl">Details confidence</p>'
            f'<p class="val">{row["details_confidence"]}</p>'
            f'<p class="lbl">Bounding box (xyxy)</p>'
            f'<p class="val">{row["box_xyxy"]}</p>'
            f'<p class="muted">{notes}</p>'
            "</div>"
        )
    return "".join(cards)


def annotate(image: np.ndarray, results: list[VehicleResult]) -> None:
    for result in results:
        vl, vt, vr, vb = result.box
        label = f"{result.vehicle_type} {result.type_confidence:.2f}"
        cv2.rectangle(image, (vl, vt), (vr, vb), (0, 165, 255), 2)
        cv2.putText(
            image,
            label,
            (vl, max(20, vt - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 165, 255),
            2,
            cv2.LINE_AA,
        )
        if result.plate is not None:
            pl, pt, pr, pb = result.plate.box
            plate_label = result.plate.normalized_text or "plate"
            cv2.rectangle(image, (pl, pt), (pr, pb), (0, 200, 0), 2)
            cv2.putText(
                image,
                plate_label,
                (pl, max(20, pt - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 200, 0),
                2,
                cv2.LINE_AA,
            )


def analyze_image(image: np.ndarray | None) -> tuple[np.ndarray | None, str]:
    if image is None:
        raise gr.Error("Upload an image to analyze.")

    try:
        pipeline = get_pipeline(
            DEFAULT_VEHICLE_MODEL_PATH or None,
            DEFAULT_MODEL_PATH or None,
            DILATION_KERNEL,
            LLM_ENABLED,
            LLM_MODEL,
            LLM_URL,
        )
        image_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        results = pipeline.process(image_bgr)
    except (FileNotFoundError, ValueError) as error:
        raise gr.Error(str(error)) from error

    annotate(image_bgr, results)
    rows = [
        {
            "type": result.vehicle_type,
            "type_confidence": round(result.type_confidence, 3),
            "color": result.details.color if result.details else "—",
            "model": result.details.make_model if result.details else "—",
            "plate": _plate_text(result),
            "details_confidence": (
                round(result.details.confidence, 3) if result.details else "—"
            ),
            "notes": result.details.notes if result.details else "",
            "box_xyxy": list(result.box),
        }
        for result in results
    ]
    return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB), format_vehicles(rows)


with gr.Blocks(css=CSS, js=DARK_MODE_JS, title="Vehicle Understanding", analytics_enabled=False) as demo:
    gr.HTML(BANNER_HTML, elem_classes=["banner-wrap"])

    with gr.Column(elem_id="page"), gr.Column(elem_id="main"):
        gr.HTML(INTRO_HTML)

        with gr.Row(elem_classes=["top"]):
            with gr.Column(elem_classes=["left-col"]):
                gr.HTML(STEP_ONE_HTML)
                image_input = gr.Image(label="Input image", type="numpy")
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
            inputs=[image_input],
            outputs=[image_output, results_output],
        )


if __name__ == "__main__":
    demo.launch()
