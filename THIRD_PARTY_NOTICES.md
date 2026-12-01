Third-party notices
===================

This software uses the following third-party components. Each remains under
its own license; this notice does not grant any additional rights.

Runtime dependencies
--------------------

- Gradio 5.23.1 - Apache-2.0 - https://github.com/gradio-app/gradio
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

- `models/license-plate.onnx`: RT-DETRv2 license-plate detector from
  https://huggingface.co/Topurrra/rtdetr-license-plate-detection-onnx -
  Apache-2.0 (fine-tuned from PekingU/rtdetr_v2_r18vd, also Apache-2.0).
- PaddleOCR downloads its detection, recognition, and angle-classification
  models on first use into `~/.paddleocr`. Those models are distributed by
  PaddleOCR under Apache-2.0.

No AGPL-licensed component is used at runtime. Ultralytics, which is
AGPL-3.0, was removed from the runtime dependencies.
