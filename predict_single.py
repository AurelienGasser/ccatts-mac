#!/usr/bin/env python3
"""
Script to run RF-DETR prediction on a single image.
"""
import argparse
from pathlib import Path
from rfdetr import RFDETRMedium
from test import predict_image
from rfdetr.util.coco_classes import COCO_CLASSES


def main():
    parser = argparse.ArgumentParser(
        description="Run RF-DETR prediction on a single image"
    )
    parser.add_argument("image_path", type=str, help="Path to the image file")
    parser.add_argument(
        "--conf",
        type=float,
        default=0.5,
        help="Confidence threshold for detections (default: 0.5)",
    )

    args = parser.parse_args()

    # Validate image path
    image_path = Path(args.image_path)
    if not image_path.exists():
        print(f"Error: Image not found at {args.image_path}")
        return

    print(f"Loading RF-DETR Medium model...")
    model = RFDETRMedium()

    print(f"Running prediction on {args.image_path}")
    print(f"Confidence threshold: {args.conf}")

    predictions = predict_image(model, str(image_path), conf_threshold=args.conf)

    print(f"\nFound {len(predictions)} detections:")
    print("-" * 60)

    for idx, (confidence, class_id, box) in enumerate(predictions, 1):
        x1, y1, x2, y2 = box
        class_name = (
            COCO_CLASSES[class_id] if class_id < len(COCO_CLASSES) else str(class_id)
        )
        print(f"Detection {idx}:")
        print(f"  Class ID: {class_id}")
        print(f"  Class Name: {class_name}")
        print(f"  Confidence: {confidence:.4f}")
        print(f"  Bounding Box: [{x1:.1f}, {y1:.1f}, {x2:.1f}, {y2:.1f}]")
        print()


if __name__ == "__main__":
    main()
