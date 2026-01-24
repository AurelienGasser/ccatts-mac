#!/bin/bash

set -e

if [ $# -ne 2 ]; then
    echo "Error: Expected 2 arguments, got $#" >&2
    echo "Usage: $0 <data_root_folder> <source_data_subdir>" >&2
    exit 1
fi

BASE_DATA_DIR="$1"
SOURCE_SUBDIR="$2"

# Check that BASE_DATA_DIR exists and is a directory
if [ ! -d "$BASE_DATA_DIR" ]; then
    echo "Error: Data root folder '$BASE_DATA_DIR' does not exist or is not a directory" >&2
    exit 1
fi

# Check that BASE_DATA_DIR/SOURCE_SUBDIR exists and is a directory
if [ ! -d "$BASE_DATA_DIR/$SOURCE_SUBDIR" ]; then
    echo "Error: Source data directory '$BASE_DATA_DIR/$SOURCE_SUBDIR' does not exist or is not a directory" >&2
    exit 1
fi

# Function to merge datasets
# Args: $1 = SOURCE_FOLDER, $2 = TARGET_FOLDER
merge_datasets() {
    local SOURCE_FOLDER="$1"
    local TARGET_FOLDER="$2"

    cp -R "${BASE_DATA_DIR}/${SOURCE_SUBDIR}" "${TARGET_FOLDER}"
    cp -R "${SOURCE_FOLDER}/train/"* "${TARGET_FOLDER}/train"
    cp -R "${SOURCE_FOLDER}/test/"* "${TARGET_FOLDER}/train"
    cp -R "${SOURCE_FOLDER}/valid/"* "${TARGET_FOLDER}/train"
    cp "${BASE_DATA_DIR}/Cat-and-Dog-cctv-9/data.yaml" "${TARGET_FOLDER}/"
}

ensure_new_target_folder() {
    local TARGET_FOLDER="$1"

    if [ -d "$TARGET_FOLDER" ]; then
        echo "Error: Target folder '$TARGET_FOLDER' already exists. Aborting to avoid overwriting data." >&2
        exit 1
    fi
}

# convert bounding box
uv run convert-bb.py $BASE_DATA_DIR/$SOURCE_SUBDIR

datasets=(
    "Cat-and-Dog-cctv-9"
    "feral-cat-segmentation-5"
)

for dataset in "${datasets[@]}"; do
    TARGET_FOLDER="${BASE_DATA_DIR}/${SOURCE_SUBDIR}-merged-${dataset}"
    SOURCE_FOLDER="${BASE_DATA_DIR}/${dataset}"
    ensure_new_target_folder "$TARGET_FOLDER"
    merge_datasets "$SOURCE_FOLDER" "$TARGET_FOLDER"
done


TARGET_FOLDER="${BASE_DATA_DIR}/${SOURCE_SUBDIR}-merged-all"
ensure_new_target_folder "$TARGET_FOLDER"
merge_datasets "${BASE_DATA_DIR}/${datasets[0]}" "$TARGET_FOLDER"
merge_datasets "${BASE_DATA_DIR}/${datasets[1]}" "$TARGET_FOLDER"

