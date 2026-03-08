import os
import re
import shutil
from pathlib import Path
import tempfile
from ultralytics import YOLO
import argparse
from PIL import Image
from rfdetr import RFDETRMedium, RFDETRNano, RFDETRSmall
import numpy as np
import yaml
from transformers import DetrImageProcessor, DetrForObjectDetection
import torch
from PIL import Image

SPLIT = "test"
remapped_data_folder = None


def test_model(
    data_yaml: str,
    model_path: str,
    device: str = "mps",
    conf: float = 0.001,
    use_yolo_val_method: bool = False,
    dogs: bool = False,
):
    """
    Test a YOLO or DETR model on a dataset.

    Args:
        model_path: Path to the model weights file
        data_yaml: Path to the dataset YAML file
        device: Device to run on ('mps', 'cuda', 'cpu')
        conf: Confidence threshold (default: 0.001)

    Returns:
        Validation results object from YOLO
    """

    res = None
    if model_path.startswith("rf-detr"):
        res = test_rfdetr(model_path, data_yaml, conf_threshold=conf, split=SPLIT, dogs=dogs)
    elif model_path.startswith("detr"):
        res = test_detr(model_path, data_yaml, conf_threshold=conf, split=SPLIT, dogs=dogs)
    else:
        # Default to YOLO
        res = test_yolo(
            model_path, data_yaml, device, conf, use_val_method=use_yolo_val_method, dogs=dogs
        )

    precision = res.results_dict.get('metrics/precision(B)', 'N/A')
    recall = res.results_dict.get('metrics/recall(B)', 'N/A')
    results = {
            'precision': precision,
            'recall': recall,
            'f1': 2 * precision * recall / (precision + recall) if precision != 'N/A' and recall != 'N/A' and (precision + recall) > 0 else 'N/A',
            'mAP50': res.results_dict.get('metrics/mAP50(B)', 'N/A'),
            'mAP50-95': res.results_dict.get('metrics/mAP50-95(B)', 'N/A'),
        }

    return results


def test_yolo(model_path, data_yaml, device, conf, use_val_method=False, dogs=False):
    model = YOLO(model_path, verbose=False)
    # augment?
    # agnostic_nms?
    # single_cls?
    name = f"val-{data_yaml.split("/")[-2]}"
    kwargs = {
        "split": SPLIT,
        "data": data_yaml,
        "verbose": False,
        "device": device,
        "conf": conf,
        # "save_json": True,
        # "save_txt": True,
        # "save_conf": True,
        # "visualize": True,
        "name": name,
    }
    model_filename = os.path.basename(model_path)
    if re.search(r"^yolo[0-9]+[nsmlx]\.pt$", model_filename):
        kwargs["project"] = model_filename.replace(".pt", "")
        original_dataset_dir = Path(data_yaml).parent
        new_dataset_dir = remap_annotations(original_dataset_dir)
        kwargs["classes"] = [15, 16] if dogs else [15]
        kwargs["data"] = str(Path(new_dataset_dir) / "data.yaml")
    else:
        kwargs["project"] = model_path.split("/")[-3]

    if use_val_method:
        return model.val(**kwargs)

    conf_threshold = kwargs["conf"]
    data_yaml = kwargs["data"]
    split = kwargs["split"]
    classes = kwargs["classes"]

    images_with_annotations = get_images(data_yaml, split)
    if len(images_with_annotations) == 0:
        print("No images to test.")
        return empty_result()

    iou_thresholds = [0.5 + 0.05 * i for i in range(10)]
    all_predictions = []  # (confidence, class_id, {iou_thresh: matched})
    total_ground_truths = 0

    # Process each image
    for img_idx, (img_path, gt_annotations) in enumerate(images_with_annotations):
        # if (img_idx + 1) % 50 == 0:
        #     print(f"Processing image {img_idx + 1}/{len(images_with_annotations)}")
        total_ground_truths += len(gt_annotations)
        predictions = predict_yolo(model, img_path, classes, conf_threshold)
        new_predictions = process_predictions(
            predictions, gt_annotations, iou_thresholds, classes
        )
        all_predictions.extend(new_predictions)

    metrics = calculate_metrics_from_matches(
        all_predictions, total_ground_truths, iou_thresholds
    )

    return type("obj", (object,), {"results_dict": metrics})()


def empty_result():
    return type(
        "obj",
        (object,),
        {
            "results_dict": {
                "metrics/precision(B)": 0.0,
                "metrics/recall(B)": 0.0,
                "metrics/mAP50(B)": 0.0,
                "metrics/mAP50-95(B)": 0.0,
            }
        },
    )()


def predict_yolo(model, image_path: str, classes, conf_threshold: float):
    results = model.predict(
        source=image_path,
        conf=conf_threshold,
        save=False,
        verbose=False,
        classes=classes,
        device="mps",
    )
    result = results[0]
    predictions = []
    for i, box in enumerate(result.boxes):
        cls = int(box.cls[0])
        conf = float(box.conf[0])
        coords = box.xyxy[0].tolist()
        predictions.append((conf, cls, coords))
    return predictions


def remap_annotations(original_dataset_dir: str) -> str:
    global remapped_data_folder
    if not remapped_data_folder:
        print(
            "copying dataset to temporary directory and remapping labels... ",
            end="",
            flush=True,
        )
        remapped_data_folder = tempfile.mkdtemp()
        shutil.copytree(original_dataset_dir, remapped_data_folder, dirs_exist_ok=True)
        for label_file in (Path(remapped_data_folder) / SPLIT / "labels").glob("*.txt"):
            with open(label_file, "r") as f:
                lines = f.readlines()
            mapped_lines = []
            for line in lines:
                parts = line.split()
                if parts[0] == "0":
                    parts[0] = "15"  # Swap index 0 for 15
                mapped_lines.append(" ".join(parts))

            with open(
                os.path.join(remapped_data_folder, SPLIT, "labels", label_file.name),
                "w",
            ) as f:
                f.write("\n".join(mapped_lines))
        with open(os.path.join(remapped_data_folder, "data.yaml"), "w") as f:
            f.write("train: ../train/images\n")
            f.write("val: ../valid/images\n")
            f.write("test: ../test/images\n")
            f.write("nc: 16\n")
            f.write(
                "names: ['0', '1', '2', '3', '4', '5', '6', '7', '8', '9', '10', '11', '12', '13', '14', 'cat']\n"
            )
        print("done.")
    return remapped_data_folder


def calculate_iou(box1, box2):
    """
    Calculate IoU between two boxes in xyxy format.

    Args:
        box1: [x1, y1, x2, y2]
        box2: [x1, y1, x2, y2]

    Returns:
        IoU value
    """
    x1_inter = max(box1[0], box2[0])
    y1_inter = max(box1[1], box2[1])
    x2_inter = min(box1[2], box2[2])
    y2_inter = min(box1[3], box2[3])

    if x2_inter < x1_inter or y2_inter < y1_inter:
        return 0.0

    inter_area = (x2_inter - x1_inter) * (y2_inter - y1_inter)
    box1_area = (box1[2] - box1[0]) * (box1[3] - box1[1])
    box2_area = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union_area = box1_area + box2_area - inter_area

    return inter_area / union_area if union_area > 0 else 0.0


def yolo_to_xyxy(yolo_box, img_width, img_height):
    """
    Convert YOLO format (x_center, y_center, width, height) normalized to xyxy format.

    Args:
        yolo_box: [x_center, y_center, width, height] all normalized (0-1)
        img_width: Image width in pixels
        img_height: Image height in pixels

    Returns:
        [x1, y1, x2, y2] in pixel coordinates
    """
    x_center, y_center, width, height = yolo_box
    x_center *= img_width
    y_center *= img_height
    width *= img_width
    height *= img_height

    x1 = x_center - width / 2
    y1 = y_center - height / 2
    x2 = x_center + width / 2
    y2 = y_center + height / 2

    return [x1, y1, x2, y2]


def load_yolo_annotations(label_path, img_width, img_height):
    annotations = []
    if not os.path.exists(label_path):
        return annotations

    with open(label_path, "r") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 5:
                class_id = int(parts[0])
                yolo_box = [float(x) for x in parts[1:5]]
                box_xyxy = yolo_to_xyxy(yolo_box, img_width, img_height)
                annotations.append((class_id, box_xyxy))

    return annotations


def calculate_metrics_from_matches(all_predictions, all_ground_truths, iou_thresholds):
    """
    Calculate precision, recall, and mAP from prediction and ground truth matches.

    Args:
        all_predictions: List of (confidence, class_id, matched) for all predictions
        all_ground_truths: Total number of ground truth boxes
        iou_thresholds: List of IoU thresholds to evaluate

    Returns:
        Dict with precision, recall, mAP50, and mAP50-95
    """
    if len(all_predictions) == 0:
        return {
            "metrics/precision(B)": 0.0,
            "metrics/recall(B)": 0.0,
            "metrics/mAP50(B)": 0.0,
            "metrics/mAP50-95(B)": 0.0,
        }

    # Sort predictions by confidence (descending)
    all_predictions.sort(key=lambda x: x[0], reverse=True)

    # Calculate precision and recall at each threshold
    aps = []

    for iou_thresh in iou_thresholds:
        true_positives = 0
        false_positives = 0

        precisions = []
        recalls = []

        for conf, class_id, matches in all_predictions:
            matched_at_thresh = matches.get(iou_thresh, False)

            if matched_at_thresh:
                true_positives += 1
            else:
                false_positives += 1

            precision = (
                true_positives / (true_positives + false_positives)
                if (true_positives + false_positives) > 0
                else 0
            )
            recall = true_positives / all_ground_truths if all_ground_truths > 0 else 0

            precisions.append(precision)
            recalls.append(recall)

        # Calculate AP using 101-point interpolation (COCO-style)
        ap = 0.0
        if len(recalls) > 0 and max(recalls) > 0:
            # Use 101 recall thresholds from 0.0 to 1.0
            recall_thresholds = np.linspace(0, 1, 101)
            interpolated_precisions = []

            for r_thresh in recall_thresholds:
                # Find maximum precision at recall >= r_thresh
                max_prec = 0.0
                for i, r in enumerate(recalls):
                    if r >= r_thresh:
                        max_prec = max(max_prec, precisions[i])
                interpolated_precisions.append(max_prec)

            ap = np.mean(interpolated_precisions)

        aps.append(ap)

    # Get final precision and recall at IoU=0.5
    final_tp = sum(1 for _, _, matches in all_predictions if matches.get(0.5, False))
    final_precision = final_tp / len(all_predictions) if len(all_predictions) > 0 else 0
    final_recall = final_tp / all_ground_truths if all_ground_truths > 0 else 0

    # mAP50 is AP at IoU=0.5
    map50 = aps[0] if len(aps) > 0 else 0.0

    # mAP50-95 is average of APs from IoU=0.5 to 0.95
    map50_95 = np.mean(aps) if len(aps) > 0 else 0.0

    return {
        "metrics/precision(B)": final_precision,
        "metrics/recall(B)": final_recall,
        "metrics/mAP50(B)": map50,
        "metrics/mAP50-95(B)": map50_95,
    }


def test_detr(model_path, data_yaml: str, conf_threshold: float, split: str = "test", dogs: bool = False):
    # Load model and processor
    print("Loading DETR model...")

    if model_path == "detr-resnet-50":
        model_name = "facebook/detr-resnet-50"
    elif model_path == "detr-resnet-101":
        model_name = "facebook/detr-resnet-101"
    else:
        raise Exception(f"Unsupported DETR model: {model_path}")

    processor = DetrImageProcessor.from_pretrained(model_name)
    model = DetrForObjectDetection.from_pretrained(model_name)

    images_with_annotations = get_images(data_yaml, split)
    if len(images_with_annotations) == 0:
        print("No images to test.")
        return empty_result()

    iou_thresholds = [0.5 + 0.05 * i for i in range(10)]
    all_predictions = []
    total_ground_truths = 0

    # Process each image
    for img_idx, (img_path, gt_annotations) in enumerate(images_with_annotations):
        # if (img_idx + 1) % 50 == 0:
        #     print(f"Processing image {img_idx + 1}/{len(images_with_annotations)}")

        total_ground_truths += len(gt_annotations)
        detr_predictions = predict_detr(model, processor, img_path, conf_threshold)[0]

        # transform to RF-DETR format
        rfdetr_predictions = []
        for idx in range(len(detr_predictions["scores"])):
            confidence = detr_predictions["scores"][idx].item()
            class_id = detr_predictions["labels"][idx].item()
            box = detr_predictions["boxes"][idx].tolist()
            rfdetr_predictions.append((confidence, class_id, box))

        new_predictions = process_predictions(
            rfdetr_predictions,
            gt_annotations,
            iou_thresholds,
            [17, 18] if dogs else [17],
        )
        all_predictions.extend(new_predictions)

    metrics = calculate_metrics_from_matches(
        all_predictions, total_ground_truths, iou_thresholds
    )

    print("\nValidation complete:")
    print(f"  Total predictions: {len(all_predictions)}")
    print(f"  Total ground truths: {total_ground_truths}")
    print(f"  Precision: {metrics['metrics/precision(B)']:.4f}")
    print(f"  Recall: {metrics['metrics/recall(B)']:.4f}")
    print(f"  mAP50: {metrics['metrics/mAP50(B)']:.4f}")
    print(f"  mAP50-95: {metrics['metrics/mAP50-95(B)']:.4f}")

    # Return results in YOLO format
    return type("obj", (object,), {"results_dict": metrics})()


def predict_detr(model, processor, image_path: str, conf_threshold):
    image = Image.open(image_path).convert("RGB")
    inputs = processor(images=image, return_tensors="pt")
    with torch.no_grad():
        outputs = model(**inputs)
    target_sizes = torch.tensor([image.size[::-1]])
    results = processor.post_process_object_detection(
        outputs, target_sizes=target_sizes, threshold=conf_threshold
    )
    return results


def test_rfdetr(model_path, data_yaml: str, conf_threshold: float, split: str = "test", dogs: bool = False):
    if model_path == "rf-detr-m":
        model = RFDETRMedium()
    elif model_path == "rf-detr-s":
        model = RFDETRSmall()
    elif model_path == "rf-detr-n":
        model = RFDETRNano()
    else:
        raise Exception(f"Unsupported RF-DETR model: {model_path}")

    model.optimize_for_inference()
    images_with_annotations = get_images(data_yaml, split)
    if len(images_with_annotations) == 0:
        print("No images to test.")
        return empty_result()

    # IoU thresholds for mAP calculation (0.5 to 0.95 in steps of 0.05)
    iou_thresholds = [0.5 + 0.05 * i for i in range(10)]

    all_predictions = []  # (confidence, class_id, {iou_thresh: matched})
    total_ground_truths = 0

    # Process each image
    for img_idx, (img_path, gt_annotations) in enumerate(images_with_annotations):
        # if (img_idx + 1) % 50 == 0:
        #     print(f"Processing image {img_idx + 1}/{len(images_with_annotations)}")
        total_ground_truths += len(gt_annotations)
        predictions = predict_rfdetr(model, img_path, conf_threshold)
        new_predictions = process_predictions(
            predictions, gt_annotations, iou_thresholds, [17, 18] if dogs else [17]
        )
        all_predictions.extend(new_predictions)

    metrics = calculate_metrics_from_matches(
        all_predictions, total_ground_truths, iou_thresholds
    )

    print("\nValidation complete:")
    print(f"  Total predictions: {len(all_predictions)}")
    print(f"  Total ground truths: {total_ground_truths}")
    print(f"  Precision: {metrics['metrics/precision(B)']:.4f}")
    print(f"  Recall: {metrics['metrics/recall(B)']:.4f}")
    print(f"  mAP50: {metrics['metrics/mAP50(B)']:.4f}")
    print(f"  mAP50-95: {metrics['metrics/mAP50-95(B)']:.4f}")

    # Return results in YOLO format
    return type("obj", (object,), {"results_dict": metrics})()


def predict_rfdetr(model, image_path: str, conf_threshold: float = 0.5):
    """
    Run prediction on a single image using RF-DETR model.

    Args:
        model: RF-DETR model instance (e.g., RFDETRMedium())
        image_path: Path to the image file
        conf_threshold: Confidence threshold for detections (default: 0.5)

    Returns:
        List of detections, where each detection is a tuple of:
        (confidence, class_id, box_xyxy)
        box_xyxy is [x1, y1, x2, y2] in pixel coordinates
    """
    # Load image
    image = Image.open(image_path).convert("RGB")

    # Run inference
    detections = model.predict(image, threshold=conf_threshold)

    # Convert detections to list of (confidence, class_id, box_xyxy)
    predictions = []
    if detections is not None and len(detections) > 0:
        for i in range(len(detections)):
            box = detections.xyxy[i]
            class_id = int(detections.class_id[i])
            confidence = (
                float(detections.confidence[i])
                if hasattr(detections, "confidence")
                else 1.0
            )
            predictions.append((confidence, class_id, box.tolist()))

    return predictions


def process_predictions(predictions, gt_annotations, iou_thresholds, classes):

    res = []
    # Filter predictions for cat class (17) and dog class (18)
    cat_predictions = [
        (conf, cls, box) for conf, cls, box in predictions if cls in classes
    ]

    # Sort predictions by confidence (descending) for proper matching
    cat_predictions.sort(key=lambda x: x[0], reverse=True)

    # For each IoU threshold, track which ground truths have been matched
    gt_matched = {iou_thresh: set() for iou_thresh in iou_thresholds}

    # Match predictions to ground truths at different IoU thresholds
    for pred_conf, pred_class, pred_box in cat_predictions:
        matches = {}

        for iou_thresh in iou_thresholds:
            matched = False
            best_iou = 0.0
            best_gt_idx = -1

            # Find best matching ground truth that hasn't been matched yet
            for gt_idx, (_, gt_box) in enumerate(gt_annotations):
                # Skip if this ground truth is already matched at this threshold
                if gt_idx in gt_matched[iou_thresh]:
                    continue

                iou = calculate_iou(pred_box, gt_box)
                if iou >= iou_thresh and iou > best_iou:
                    best_iou = iou
                    best_gt_idx = gt_idx
                    matched = True

            # Mark the ground truth as matched if we found one
            if matched and best_gt_idx >= 0:
                gt_matched[iou_thresh].add(best_gt_idx)

            matches[iou_thresh] = matched

        res.append((pred_conf, pred_class, matches))

    return res


def get_images(data_yaml: str, split: str):

    with open(data_yaml, "r") as f:
        data_config = yaml.safe_load(f)

    # Get dataset root directory
    dataset_root = Path(data_yaml).parent

    # Get image directory path
    if split in data_config:
        images_dir = dataset_root / data_config[split].replace("../", "")
    else:
        images_dir = dataset_root / split / "images"

    labels_dir = images_dir.parent / "labels"

    # Get all image files
    image_files = []
    for ext in ["*.jpg", "*.jpeg", "*.png", "*.bmp"]:
        image_files.extend(list(images_dir.glob(ext)))

    if len(image_files) == 0:
        print(f"Warning: No images found in {images_dir}")
        return [], []

    images = []

    for _, img_path in enumerate(image_files):
        image = Image.open(img_path).convert("RGB")
        img_width, img_height = image.size

        # Load ground truth annotations
        label_path = labels_dir / (img_path.stem + ".txt")
        gt_annotations = load_yolo_annotations(label_path, img_width, img_height)
        images.append((img_path, gt_annotations))

    return images


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Test performance of model on dataset")
    parser.add_argument("model_path", type=str)
    parser.add_argument("data_yaml", type=str)
    parser.add_argument(
        "--conf", type=float, default=0.001, help="Confidence threshold (default: 0.25)"
    )

    args = parser.parse_args()

    print(f"Testing with confidence threshold: {args.conf}")
    val = test_model(args.data_yaml, args.model_path, conf=args.conf)
    print(val.results_dict)
