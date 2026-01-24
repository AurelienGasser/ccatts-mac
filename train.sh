#!/bin/bash

set -v

for i in 12-counter-kitchen-rest merged-12-Cat-and-Dog merged-12-Cat-and-Dog-feral merged-12-feral; do
    uv run train.py data/$i/ yolo12n.pt | tee log-$i.txt || uv run train.py data/$i/ yolo12n.pt --device cpu | tee log-$i-cpu.txt
done

# PYTORCH_ENABLE_MPS_FALLBACK=1 yolo detect train model=yolo12n.pt data=data/merged-10-no-augmentation-feral-cat-segmentation/data.yaml epochs=100 imgsz=640 device=mps | tee log-merged-10-no-augmentation-feral-cat-segmentation.txt
# PYTORCH_ENABLE_MPS_FALLBACK=1 yolo detect train model=yolo12n.pt data=data/merged-10-no-augmentation-Cat-and-Dog-cctv-feral-cat-segmentation/data.yaml epochs=100 imgsz=640 device=mps | tee log-merged-10-no-augmentation-Cat-and-Dog-cctv-feral-cat-segmentation.txt
