import os
import argparse
from PIL import Image


def crop_and_resize(input_folder, output_folder, size=(640, 640), crop='middle'):
    # Create output directory if it doesn't exist
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    for filename in os.listdir(input_folder):
        if filename.lower().endswith((".png", ".jpg", ".jpeg", ".webp", ".bmp")):
            img_path = os.path.join(input_folder, filename)
            save_path = os.path.join(output_folder, filename)

            if os.path.exists(save_path):
                continue

            with Image.open(img_path) as img:
                # Get current dimensions
                width, height = img.size

                # Determine the box for a center crop
                min_dimension = min(width, height)
                left = (width - min_dimension) / 2
                top = (height - min_dimension) / 2
                right = width - (width - min_dimension) / 2
                bottom = (height + min_dimension) / 2

                if crop == 'left':
                    left = 0
                    right = min_dimension
                elif crop == 'right':
                    left = width - min_dimension
                    right = width

                # Crop to a square and then resize to target
                img_cropped = img.crop((left, top, right, bottom))
                img_resized = img_cropped.resize(size, Image.LANCZOS)

                # Save to the output folder

                img_resized.save(save_path)
                print(f"Processed: {filename}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Crop and resize images to a square format"
    )
    parser.add_argument("input_folder", help="Input folder containing images")
    parser.add_argument("output_folder", help="Output folder for processed images")
    parser.add_argument(
        "--size",
        type=int,
        nargs=2,
        default=[640, 640],
        metavar=("WIDTH", "HEIGHT"),
        help="Target size for resized images (default: 640 640)",
    )
    parser.add_argument(
        "--crop",
        type=str,
        choices=["left", "middle", "right"],
        default="middle",
        help="Crop position for non-square images (default: middle)",
    )

    args = parser.parse_args()

    crop_and_resize(args.input_folder, args.output_folder, tuple(args.size), args.crop)
