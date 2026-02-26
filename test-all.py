#!/usr/bin/env python3
"""
Test multiple YOLO models and display results in a table.
Usage:
    python test-all.py model1.pt model2.pt ...
    python test-all.py --file models.txt
"""

import argparse
import csv
import shutil
import sys
from datetime import datetime
from pathlib import Path
from typing import List, Tuple, Dict, Any

from test import test_model


def run_test(data_yaml: str, model_path: str, conf: float) -> Tuple[str, Dict[str, Any]]:
    try:
        val_results = test_model(data_yaml, model_path, conf=conf)
        results = {
            'precision': val_results.results_dict.get('metrics/precision(B)', 'N/A'),
            'recall': val_results.results_dict.get('metrics/recall(B)', 'N/A'),
            'mAP50': val_results.results_dict.get('metrics/mAP50(B)', 'N/A'),
            'mAP50-95': val_results.results_dict.get('metrics/mAP50-95(B)', 'N/A'),
        }
        return model_path, results
    except Exception as e:
        return model_path, {'error': str(e)}


def read_models_from_file(filepath: str) -> List[str]:
    """
    Read model paths from a file (one per line).

    Args:
        filepath: Path to the file containing model paths

    Returns:
        List of model paths
    """
    models = []
    with open(filepath, 'r') as f:
        for line in f:
            line = line.strip()
            # Skip empty lines and comments
            if line and not line.startswith('#'):
                models.append(line)
    return models


def format_table(results: List[Tuple[str, Dict[str, Any]]], data_yaml: str, conf: float) -> List[str]:
    """
    Format results as a table.

    Args:
        results: List of (model_path, results_dict) tuples
        data_yaml: Path to the data YAML file used for testing
        conf: Confidence threshold used for testing

    Returns:
        List of strings representing the formatted table lines
    """
    if not results:
        return ["No results to display"]

    lines = []

    # Add data_yaml and confidence info at the top if provided
    lines.append(f"Data YAML: {data_yaml}")
    lines.append(f"Confidence: {conf}")
    lines.append("")

    # Calculate column widths
    max_model_width = max(len(model) for model, _ in results)
    max_model_width = max(max_model_width, len("Model"))
    max_model_width = min(max_model_width, 80)  # Cap at 80 chars

    # Build header
    header = f"{'Model':<{max_model_width}} | {'Precision':<10} | {'Recall':<10} | {'mAP50':<10} | {'mAP50-95':<10}"
    separator = "-" * len(header)

    lines.append(separator)
    lines.append(header)
    lines.append(separator)

    # Build results rows
    for model, result in results:
        end_of_model_path = "/".join(model.split("/")[-3:])  # Get last 3 parts of the path
        # Truncate model path if too long
        display_model = end_of_model_path if len(end_of_model_path) <= max_model_width else "..." + end_of_model_path[-(max_model_width-3):]

        if 'error' in result:
            error_msg = result['error'][:40]  # Truncate error message
            lines.append(f"{display_model:<{max_model_width}} | ERROR: {error_msg}")
        else:
            precision = f"{result['precision']:.4f}" if isinstance(result['precision'], float) else str(result['precision'])
            recall = f"{result['recall']:.4f}" if isinstance(result['recall'], float) else str(result['recall'])
            map50 = f"{result['mAP50']:.4f}" if isinstance(result['mAP50'], float) else str(result['mAP50'])
            map50_95 = f"{result['mAP50-95']:.4f}" if isinstance(result['mAP50-95'], float) else str(result['mAP50-95'])

            lines.append(f"{display_model:<{max_model_width}} | {precision:<10} | {recall:<10} | {map50:<10} | {map50_95:<10}")

    lines.append(separator)

    return lines


def print_table(results: List[Tuple[str, Dict[str, Any]]], data_yaml: str, conf: float):
    """
    Print results in a formatted table.

    Args:
        results: List of (model_path, results_dict) tuples
        data_yaml: Path to the data YAML file used for testing
        conf: Confidence threshold used for testing
    """
    lines = format_table(results, data_yaml, conf)
    for line in lines:
        print(line)


def backup_file(filepath: str):
    """
    Backup a file if it exists by renaming it with a timestamp.

    Args:
        filepath: Path to the file to backup
    """
    path = Path(filepath)
    if path.exists():
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        backup_path = path.with_name(f"{path.stem}.backup.{timestamp}{path.suffix}")
        shutil.copy2(path, backup_path)
        print(f"Backed up {filepath} to {backup_path.name}")


def write_csv(results: List[Tuple[str, Dict[str, Any]]], filepath: str, data_yaml: str, conf: float):
    """
    Write results to a CSV file.

    Args:
        results: List of (model_path, results_dict) tuples
        filepath: Path to the output CSV file
        data_yaml: Path to the data YAML file used for testing
        conf: Confidence threshold used for testing
    """
    with open(filepath, 'w', newline='') as f:
        writer = csv.writer(f)

        # Write column headers
        writer.writerow([f'Model (data = {data_yaml}, conf = {conf})', 'Precision', 'Recall', 'mAP50', 'mAP50-95', 'Error'])

        # Write results
        for model, result in results:
            precision = result['precision']
            recall = result['recall']
            map50 = result['mAP50']
            map50_95 = result['mAP50-95']
            writer.writerow([model, precision, recall, map50, map50_95, ''])


def main():
    parser = argparse.ArgumentParser(
        description="Test multiple YOLO models and display results in a table"
    )
    parser.add_argument(
        "-f", "--file",
        help="File containing model paths (one per line)"
    )
    parser.add_argument(
        "-d", "--data-yaml",
        help="Path to the data YAML file"
    )
    parser.add_argument(
        "--conf", type=float, default=0.001,
        help="Confidence threshold (default: 0.001)"
    )

    args = parser.parse_args()

    # Collect model paths
    models = []

    if args.file:
        if not Path(args.file).exists():
            print(f"Error: File '{args.file}' not found", file=sys.stderr)
            sys.exit(1)
        models.extend(read_models_from_file(args.file))

    if not models:
        print("Error: No models specified. Use --file", file=sys.stderr)
        parser.print_help()
        sys.exit(1)

    # Test each model and collect results
    print(f"Testing {len(models)} models with confidence threshold: {args.conf}\n")
    results = []

    for i, model in enumerate(models, 1):
        print(f"[{i}/{len(models)}] Testing: {model}")
        model_path, result = run_test(args.data_yaml, model, args.conf)
        if 'error' in result:
            print(f"Error testing model '{model}': {result['error']}", file=sys.stderr)
            exit(1)
        results.append((model_path, result))

    results.sort(key=lambda x: -x[1]['mAP50'])

    # Display results table
    print("\n" + "=" * 80)
    print("RESULTS")
    print("=" * 80 + "\n")
    print_table(results, args.data_yaml, args.conf)

    # Backup old results files if they exist
    backup_file('results.txt')
    backup_file('results.csv')

    # Write results to files
    with open('results.txt', 'w') as f:
        table_lines = format_table(results, args.data_yaml, args.conf)
        for line in table_lines:
            f.write(line + "\n")

    write_csv(results, 'results.csv', args.data_yaml, args.conf)

    print("\nResults written to results.txt and results.csv")


if __name__ == "__main__":
    main()
