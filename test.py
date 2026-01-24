import os
import re
import shutil
from pathlib import Path
import tempfile
from ultralytics import YOLO
import argparse

SPLIT = "test"
remapped_data_folder = None


def test_model(data_yaml: str, model_path: str, device: str = "mps"):
    """
    Test a YOLO model on a dataset.

    Args:
        model_path: Path to the model weights file
        data_yaml: Path to the dataset YAML file
        device: Device to run on ('mps', 'cuda', 'cpu')

    Returns:
        Validation results object from YOLO
    """

    model = YOLO(model_path, verbose=False)
    # conf?
    # augment?
    # agnostic_nms?
    # single_cls?
    name = f"val-{data_yaml.split("/")[-2]}"
    kwargs = {
        "split": SPLIT,
        "data": data_yaml,
        "verbose": False,
        "device": device,
        "conf": 0.25,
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
        kwargs["classes"] = [15]
        kwargs["data"] = str(Path(new_dataset_dir) / "data.yaml")
    else:
        kwargs["project"] = model_path.split("/")[-3]

    return model.val(**kwargs)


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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Test performance of model on dataset")
    parser.add_argument("model_path", type=str)
    parser.add_argument("data_yaml", type=str)

    args = parser.parse_args()

    val = test_model(args.data_yaml, args.model_path)
    print(val.results_dict)
