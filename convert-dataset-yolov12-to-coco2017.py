import os
import json
import cv2
import argparse
from pathlib import Path
import yaml

def yolo_to_coco(src_dir, out_dir):
    src_path = Path(src_dir)
    out_path = Path(out_dir)

    # 1. Load data.yaml for class names
    yaml_path = src_path / 'data.yaml'
    if not yaml_path.exists():
        print(f"❌ Error: {yaml_path} not found.")
        return

    with open(yaml_path, 'r') as f:
        data_config = yaml.safe_load(f)

    categories = []
    names = data_config.get('names', [])
    if isinstance(names, dict): # Handle dict format {0: 'cat', 1: 'dog'}
        for id, name in names.items():
            categories.append({"id": int(id), "name": name, "supercategory": "none"})
    else: # Handle list format ['cat', 'dog']
        for id, name in enumerate(names):
            categories.append({"id": id, "name": name, "supercategory": "none"})

    # 2. Setup COCO structure
    splits = ['train', 'val', 'test']
    (out_path / 'annotations').mkdir(parents=True, exist_ok=True)

    for split in splits:
        img_dir = src_path / split / 'images'
        lbl_dir = src_path / split / 'labels'
        if split == 'val':
            img_dir = src_path / 'valid' / 'images'
            lbl_dir = src_path / 'valid' / 'labels'

        # Fallback for flat structure
        if not img_dir.exists(): img_dir = src_path / split
        if not lbl_dir.exists(): lbl_dir = src_path / split

        if not img_dir.exists():
            print(f"⚠️ Skipping {split}: images folder not found.")
            continue

        dest_img_dir = out_path / f"{split}2017"
        dest_img_dir.mkdir(parents=True, exist_ok=True)

        coco_output = {
            "images": [],
            "annotations": [],
            "categories": categories
        }

        ann_id = 1
        img_id = 1
        valid_exts = ('.jpg', '.jpeg', '.png', '.bmp')

        print(f"📦 Processing {split}...")

        for img_file in img_dir.iterdir():
            if img_file.suffix.lower() not in valid_exts:
                continue

            # Load image to get width/height
            img = cv2.imread(str(img_file))
            if img is None: continue
            h, w, _ = img.shape

            # Add to COCO images
            coco_output["images"].append({
                "id": img_id,
                "file_name": img_file.name,
                "width": w,
                "height": h
            })

            # Process Label
            lbl_file = lbl_dir / f"{img_file.stem}.txt"
            if lbl_file.exists():
                with open(lbl_file, 'r') as f:
                    for line in f:
                        parts = line.strip().split()
                        if len(parts) < 5: continue

                        cls_id = int(parts[0])
                        x_n, y_n, w_n, h_n = map(float, parts[1:5])

                        # YOLO (normalized center xywh) -> COCO (pixel top-left xywh)
                        width = w_n * w
                        height = h_n * h
                        x_min = (x_n * w) - (width / 2)
                        y_min = (y_n * h) - (height / 2)

                        coco_output["annotations"].append({
                            "id": ann_id,
                            "image_id": img_id,
                            "category_id": cls_id,
                            "bbox": [round(x_min, 2), round(y_min, 2), round(width, 2), round(height, 2)],
                            "area": round(width * height, 2),
                            "iscrowd": 0
                        })
                        ann_id += 1

            # Copy image to new location
            import shutil
            shutil.copy2(img_file, dest_img_dir / img_file.name)

            img_id += 1

        # Save JSON
        json_file = out_path / 'annotations' / f"instances_{split}2017.json"
        with open(json_file, 'w') as f:
            json.dump(coco_output, f, indent=4)

        print(f"✅ Saved {json_file}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Convert YOLOv12 to COCO 2017 format.")
    parser.add_argument("--src", type=str, required=True, help="YOLOv12 dataset root")
    parser.add_argument("--out", type=str, required=True, help="Output COCO dataset path")

    args = parser.parse_args()
    yolo_to_coco(args.src, args.out)
