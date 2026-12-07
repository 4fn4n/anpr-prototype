Third-party notices
===================

This software uses the following third-party components. Each remains under
its own license; this notice does not grant any additional rights.

Runtime dependencies
--------------------

- FastAPI 0.162.5 - MIT - https://github.com/fastapi/fastapi
- Uvicorn 0.54.0 - BSD-3-Clause - https://github.com/encode/uvicorn
- Pydantic 2.14.4 - MIT - https://github.com/pydantic/pydantic
- python-multipart 0.0.32 - Apache-2.0 - https://github.com/Kludex/python-multipart
- Requests 2.34.2 - Apache-2.0 - https://github.com/psf/requests
- NumPy 1.26.4 - BSD-3-Clause - https://numpy.org
- ONNX Runtime 1.20.1 - MIT - https://github.com/microsoft/onnxruntime
  - coloredlogs - MIT
  - flatbuffers - Apache-2.0
  - humanfriendly - MIT
  - pyreadline3 - BSD
- OpenCV (opencv-python / opencv-contrib-python) 4.10.0.84 - Apache-2.0 -
  https://opencv.org
- PaddleOCR 2.10.0 - Apache-2.0 - https://github.com/PaddlePaddle/PaddleOCR
- PaddlePaddle 2.6.2 - Apache-2.0 - https://github.com/PaddlePaddle/Paddle

Model weights
-------------

- `models/yolox_plates_s.onnx`: YOLOX-S license-plate detector from
  https://huggingface.co/autolane/yolox-s-alpr - Apache-2.0. Fine-tuned from
  the COCO `yolox_s.pth` weights on the Autolane US license-plate dataset.
- `models/vehicle_detector.onnx`: COCO YOLOX-S vehicle detector from
  https://huggingface.co/hr16/yolox-onnx - Apache-2.0 (reupload of the
  Megvii-BaseDetection/YOLOX ONNX export).
- `models/license-plate.onnx`: RT-DETRv2 license-plate detector from
  https://huggingface.co/Topurrra/rtdetr-license-plate-detection-onnx -
  Apache-2.0 (fine-tuned from PekingU/rtdetr_v2_r18vd, also Apache-2.0).
  Kept for reference; no longer used by default.
- PaddleOCR downloads its detection, recognition, and angle-classification
  models on first use into `~/.paddleocr`. Those models are distributed by
  PaddleOCR under Apache-2.0.

No AGPL-licensed component is used at runtime. Ultralytics, which is
AGPL-3.0, was removed from the runtime dependencies.

Optional local LLM
------------------

When `ANPR_LLM_ENABLED=1`, vehicle crops are sent to a locally running Ollama
server. The model is not bundled with this project. The default
`qwen2.5vl:7b` weights are Apache-2.0. No images leave the machine.
