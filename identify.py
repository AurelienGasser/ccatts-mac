import argparse
from pathlib import Path
from ultralytics import YOLO
import cv2


def test_detection(model_path: str, image_path: str, output_path: str = None, conf_threshold: float = 0.25):
    """
    Test object detection on an image using a trained YOLO model.

    Args:
        model_path: Path to the trained model (.pt file)
        image_path: Path to the input image
        output_path: Path to save the output image (optional)
        conf_threshold: Confidence threshold for detections (default: 0.25)
    """
    # Load the model
    print(f"Loading model from: {model_path}")
    model = YOLO(model_path)

    # Run inference
    print(f"Running detection on: {image_path}")
    results = model.predict(
        source=image_path,
        conf=conf_threshold,
        save=False,
        verbose=True
    )

    # Get the first result (since we're processing a single image)
    result = results[0]

    # Print detection results
    print(f"\nDetected {len(result.boxes)} objects:")
    for i, box in enumerate(result.boxes):
        cls = int(box.cls[0])
        conf = float(box.conf[0])
        class_name = model.names[cls]
        coords = box.xyxy[0].tolist()
        print(f"  {i+1}. {class_name} (confidence: {conf:.2f}) at [{coords[0]:.1f}, {coords[1]:.1f}, {coords[2]:.1f}, {coords[3]:.1f}]")

    # Generate output image with bounding boxes
    annotated_image = result.plot()

    # Determine output path
    if output_path is None:
        input_path = Path(image_path)
        output_path = input_path.parent / f"{input_path.stem}_detected{input_path.suffix}"

    # Save the output image
    cv2.imwrite(str(output_path), annotated_image)
    print(f"\nOutput saved to: {output_path}")

    return results


def main():
    parser = argparse.ArgumentParser(description="Test YOLO object detection on images in a folder")
    parser.add_argument("model_path", type=str, help="Path to the trained model (.pt file)")
    parser.add_argument("input_folder", type=str, help="Path to the input folder containing images")
    parser.add_argument("-o", "--output", type=str, required=True, help="Path to the output folder")
    parser.add_argument("-c", "--conf", type=float, default=0.25, help="Confidence threshold (default: 0.25)")

    args = parser.parse_args()

    # Validate inputs
    if not Path(args.model_path).exists():
        print(f"Error: Model file not found: {args.model_path}")
        return

    input_folder = Path(args.input_folder)
    if not input_folder.exists():
        print(f"Error: Input folder not found: {args.input_folder}")
        return

    if not input_folder.is_dir():
        print(f"Error: Input path is not a folder: {args.input_folder}")
        return

    # Create output folder
    output_folder = Path(args.output)
    if output_folder.exists():
        print(f"Error: Output folder already exists: {args.output}")
        return

    output_folder.mkdir(parents=True, exist_ok=False)

    # Get all image files
    image_extensions = {'.png', '.jpg', '.jpeg', '.PNG', '.JPG', '.JPEG'}
    image_files = [f for f in input_folder.iterdir() if f.is_file() and f.suffix in image_extensions]

    if not image_files:
        print(f"Error: No image files found in {args.input_folder}")
        return

    print(f"Found {len(image_files)} images to process\n")

    # Process each image
    for i, image_path in enumerate(sorted(image_files), 1):
        print(f"\n{'='*60}")
        print(f"Processing image {i}/{len(image_files)}")
        print(f"{'='*60}")

        output_path = output_folder / image_path.name
        test_detection(str(args.model_path), str(image_path), str(output_path), args.conf)

    print(f"\n{'='*60}")
    print(f"All done! Processed {len(image_files)} images")
    print(f"Results saved to: {output_folder}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
