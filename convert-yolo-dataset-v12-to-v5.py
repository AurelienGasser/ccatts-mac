import os
import shutil
import yaml
import argparse
from pathlib import Path

def convert_to_yolov5(src_dir, out_dir, create_empty=False):
    """
    Restructures a YOLOv12 dataset for YOLOv5 Object Detection.
    """
    src_path = Path(src_dir)
    out_path = Path(out_dir)

    if not src_path.exists():
        print(f"❌ Error: Source directory '{src_dir}' does not exist.")
        return

    # YOLOv5 standard directory structure
    splits = ['train', 'val', 'test']
    for split in splits:
        (out_path / 'images' / split).mkdir(parents=True, exist_ok=True)
        (out_path / 'labels' / split).mkdir(parents=True, exist_ok=True)

    print(f"🚀 Reorganizing: {src_path} -> {out_path}")

    valid_extensions = ('.jpg', '.jpeg', '.png', '.bmp', '.webp')

    for split in splits:
        # Check for YOLOv12 subfolders (common structure)
        img_src = src_path / split / 'images'
        lbl_src = src_path / split / 'labels'
        if split == 'val':
            img_src = src_path / 'valid' / 'images'
            lbl_src = src_path / 'valid' / 'labels'

        # Fallback for flat structure
        if not img_src.exists():
            img_src = src_path / split
        if not lbl_src.exists():
            lbl_src = src_path / split

        if not img_src.exists():
            continue

        count = 0
        bg_count = 0

        for img_file in img_src.iterdir():
            if img_file.suffix.lower() in valid_extensions:
                lbl_file = lbl_src / f"{img_file.stem}.txt"

                dest_img = out_path / 'images' / split / img_file.name
                dest_lbl = out_path / 'labels' / split / f"{img_file.stem}.txt"

                # If label exists, copy both
                if lbl_file.exists():
                    shutil.copy2(img_file, dest_img)
                    shutil.copy2(lbl_file, dest_lbl)
                    count += 1
                # If image is a background sample (no label)
                elif create_empty:
                    shutil.copy2(img_file, dest_img)
                    open(dest_lbl, 'a').close() # Create empty file
                    bg_count += 1

        print(f"✅ {split}: {count} pairs processed" + (f" (+ {bg_count} backgrounds)" if bg_count > 0 else ""))

    # YAML Migration
    old_yaml = src_path / 'data.yaml'
    new_yaml = out_path / 'dataset.yaml'

    if old_yaml.exists():
        with open(old_yaml, 'r') as f:
            data = yaml.safe_load(f)

        v5_config = {
            'path': str(out_path.absolute()),
            'train': 'images/train',
            'val': 'images/val',
            'test': 'images/test' if (out_path / 'images/test').iterdir() else '',
            'nc': data.get('nc', 0),
            'names': data.get('names', [])
        }

        with open(new_yaml, 'w') as f:
            yaml.dump(v5_config, f, sort_keys=False, default_flow_style=False)

    print(f"\n✨ Done! Config saved to: {new_yaml.absolute()}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Convert YOLOv12 dataset structure to YOLOv5 format.")

    parser.add_argument("--src", type=str, required=True, help="Path to the YOLOv12 dataset root (where data.yaml is)")
    parser.add_argument("--out", type=str, required=True, help="Path to save the YOLOv5 structured dataset")
    parser.add_argument("--bg", action="store_true", help="Include images without labels (create empty .txt files)")

    args = parser.parse_args()

    convert_to_yolov5(args.src, args.out, args.bg)
