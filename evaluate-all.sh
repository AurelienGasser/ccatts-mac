#!/bin/bash

set -e

BASE_DIR="${HOME}/Desktop/train-script/runs/detect"

for i in '10-no-augmentation' '10-no-augmentation-with-defaults' Cat-and-Dog-cctv-9 CatoCam-3 feral-cat-segmentation-5 merged-10-no-augmentation-Cat-and-Dog-cctv merged-10-no-augmentation-feral-cat-segmentation; do
    echo $i;
    dir="${BASE_DIR}/yolo12n_$i"
    tail -1 "${dir}/results.csv" | cut -d, -f6,7;
    uv run test.py "${dir}/weights/last.pt"  | grep all | gsed -E "s/\s+/ /g" | cut -d' ' -f5-6
    echo;
done
