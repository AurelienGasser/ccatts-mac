import argparse
import os
from pathlib import Path
import numpy as np
from ultralytics.utils.ops import segments2boxes
from ultralytics.data.converter import merge_multi_segment


def fix_bounding_boxes(annotation_folder):
    # List to store image filenames with bounding box annotations
    bounding_box_image_filenames = []
    bounding_boxes_fixed = 0

    # Loop over all annotation files in the folder
    for annotation_file in os.listdir(annotation_folder):
        if annotation_file.endswith('.txt'):
            with open(os.path.join(annotation_folder, annotation_file), 'r') as f:
                lines = f.readlines()
            output  = []

            # Check each line in the annotation file
            for line in lines:
                # Split the line to get the elements
                elements = line.strip().split()

                # YOLOv8 object detection (bounding box) should have 5 elements: class_id, x_center, y_center, width, height
                # Polygon annotations will have more elements (for instance segmentation)
                if len(elements) != 5:
                    bounding_boxes_fixed += 1
                    bbox = seg_to_bbox(line.strip())
                    # If we find a polygon annotation, convert it to bounding box format
                    output.append(bbox)
                else:
                    output.append(line.strip())

            # Write the fixed annotations back to the file
            with open(os.path.join(annotation_folder, annotation_file), 'w') as f:
                f.write("\n".join(output))

    return bounding_boxes_fixed


def seg_to_bbox(seg_info):
    # Example input: 5 0.046875 0.369141 0.0644531 0.384766 0.0800781 0.402344 ...
    class_id, *points = seg_info.split()
    points = [float(p) for p in points]
    # segments = np.array(points)
    # print(segments)
    # merged = merge_multi_segment(segments)
    # print(merged)
    # result = segments2boxes([s.reshape(-1, 2) for s in merged])
    # print(points)
    # bbox = result[0]
    # bbox_info = f"{class_id} {bbox[0]} {bbox[1]} {bbox[2]} {bbox[3]}"
    x_min, y_min, x_max, y_max = min(points[0::2]), min(points[1::2]), max(points[0::2]), max(points[1::2])
    width, height = x_max - x_min, y_max - y_min
    x_center, y_center = (x_min + x_max) / 2, (y_min + y_max) / 2
    bbox_info = f"{class_id} {x_center} {y_center} {width} {height}"
    return bbox_info


def main():
    parser = argparse.ArgumentParser(description='Convert polygon annotations to bounding boxes in YOLO format')
    parser.add_argument('dataset_folder', type=str, help='Path to the dataset folder')

    args = parser.parse_args()

    # Validate input
    dataset_folder = Path(args.dataset_folder)
    if not dataset_folder.exists():
        print(f"Error: Dataset folder not found: {args.dataset_folder}")
        return

    if not dataset_folder.is_dir():
        print(f"Error: Path is not a folder: {args.dataset_folder}")
        return

    # Process the annotations
    for subfolder in ["train/labels", "valid/labels", "test/labels"]:
        folder = f"{dataset_folder}/{subfolder}"
        print(f"Processing annotations in: {folder}")
        bounding_boxes_fixed = fix_bounding_boxes(str(folder))
        print(f"Fixed {bounding_boxes_fixed} polygon annotations to bounding boxes")


if __name__ == "__main__":
    main()
