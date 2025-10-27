#!/bin/bash
# Quick start script for webcam processing

python demo/body3d_video_optimized.py \
  demo/rtmdet_m_640-8xb32_coco-person.py \
  weights/rtmdet_m_8xb32-100e_coco-obj365-person-235e8209.pth \
  configs/rtmw3d-l_8xb64_cocktail14-384x288.py \
  weights/rtmw3d-l_cock14-0d4ad840_20240422.pth \
  --input webcam \
  --show \
  --show-fps \
  --device cpu \
  --output-root output \
  "$@"
