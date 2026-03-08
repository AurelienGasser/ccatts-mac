#!/usr/bin/env python3
"""
Script to run DETR prediction on a single image.
"""
import argparse
from pathlib import Path
from test import predict_detr
from rfdetr.util.coco_classes import COCO_CLASSES
from pathlib import Path
import argparse
from transformers import DetrImageProcessor, DetrForObjectDetection


def main():
    parser = argparse.ArgumentParser(
        description="Run DETR prediction on a single image"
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

    print(f"Loading DETR  model...")
    model_name = "facebook/detr-resnet-101"

    processor = DetrImageProcessor.from_pretrained(model_name)
    model = DetrForObjectDetection.from_pretrained(model_name)

    print(f"Running prediction on {args.image_path}")
    print(f"Confidence threshold: {args.conf}")

    predictions = predict_detr(
        model, processor, str(image_path), conf_threshold=args.conf
    )

    # DETR returns results with 'scores', 'labels', and 'boxes' attributes
    num_detections = len(predictions["scores"])
    print(f"\nFound {num_detections} detections:")
    print("-" * 60)

    for idx in range(num_detections):
        confidence = predictions["scores"][idx].item()
        class_id = predictions["labels"][idx].item()
        box = predictions["boxes"][idx].tolist()
        x1, y1, x2, y2 = box

        class_name = (
            COCO_CLASSES[class_id] if class_id < len(COCO_CLASSES) else str(class_id)
        )
        print(f"Detection {idx + 1}:")
        print(f"  Class ID: {class_id}")
        print(f"  Class Name: {class_name}")
        print(f"  Confidence: {confidence:.4f}")
        print(f"  Bounding Box: [{x1:.1f}, {y1:.1f}, {x2:.1f}, {y2:.1f}]")
        print()


if __name__ == "__main__":
    main()
