import argparse
from pathlib import Path
from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser(description='Train YOLO model on a dataset')
    parser.add_argument('dataset_folder', type=str, help='Path to the dataset folder containing data.yaml')
    parser.add_argument('base_model', type=str, help='Base model to use (e.g., yolo12n.pt)')
    parser.add_argument('--suffix', type=str, default='', help='Optional suffix for the output folder name')
    parser.add_argument('--device', type=str, default='mps', help='Device to use for training (default: mps)')
    parser.add_argument('--freeze', type=str, help='Layers to freeze during training, e.g. 10')

    args = parser.parse_args()

    # Extract names for output folder
    dataset_name = Path(args.dataset_folder).name
    model_name = Path(args.base_model).stem  # Remove .pt extension

    # Construct output folder name
    output_parts = [model_name, dataset_name]
    if args.freeze:
        output_parts.append(f"freeze-{args.freeze}")
    if args.suffix:
        output_parts.append(args.suffix)
    output_folder_name = '_'.join(output_parts)
    output_path = Path('results') / output_folder_name

    # Check if output folder already exists
    if output_path.exists():
        raise FileExistsError(f"Output folder already exists: {output_path}")

    # Create results directory if it doesn't exist
    Path('results').mkdir(exist_ok=True)

    # Train the model
    print(f"Training {args.base_model} on {args.dataset_folder}")
    print(f"Output will be saved to: {output_path}")

    model = YOLO(args.base_model)
    results = model.train(
        data=f"{args.dataset_folder}/data.yaml",
        epochs=100,
        imgsz=640,
        device=args.device,
        name=output_folder_name,
        exist_ok=False,  # Fail if directory exists
        freeze=args.freeze  # Layers to freeze during training
    )

    print("\nTraining complete!")
    print(f"Results saved to: {output_path}")
    print(results)


if __name__ == "__main__":
    main()
