import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
SCRIPTS = ROOT / "scripts"
DEPS = ROOT / ".deps"
if DEPS.exists() and str(DEPS) not in sys.path:
    sys.path.insert(0, str(DEPS))
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import numpy as np

from evaluate_predictions import (
    apply_fold_config,
    center_crop_to_shape,
    compute_binary_metrics,
    largest_connected_component,
    load_case_ids,
)
from sam2d3d.utils.config import load_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Sweep probability thresholds for saved predictions.")
    parser.add_argument("--config", type=str, required=True, help="Path to config json.")
    parser.add_argument("--split", type=str, default="test", choices=["train", "val", "test"])
    parser.add_argument("--fold", type=int, default=None, help="Optional single fold index.")
    parser.add_argument("--num-folds", type=int, default=None, help="Sweep all folds when provided.")
    parser.add_argument("--start", type=float, default=0.1)
    parser.add_argument("--end", type=float, default=0.9)
    parser.add_argument("--step", type=float, default=0.05)
    parser.add_argument("--largest-cc", action="store_true", help="Keep largest connected component before metrics.")
    return parser.parse_args()


def iter_thresholds(start: float, end: float, step: float) -> list[float]:
    values = []
    value = start
    while value <= end + 1e-8:
        values.append(round(value, 4))
        value += step
    return values


def collect_rows_for_config(config: dict, split: str, threshold: float, largest_cc: bool) -> list[dict]:
    run_dir = Path(config["run_dir"])
    pred_dir = run_dir / f"predictions_{split}"
    label_dir = Path(config["processed_root"]) / "labels"
    case_ids = load_case_ids(Path(config["split_json"]), split)
    rows = []

    for case_id in case_ids:
        pred_path = pred_dir / f"{case_id}.npz"
        label_path = label_dir / f"{case_id}.npz"
        if not pred_path.exists():
            raise FileNotFoundError(f"Missing prediction: {pred_path}")

        pred_data = np.load(pred_path)
        if "prob" not in pred_data:
            raise ValueError(f"Prediction does not contain prob. Rerun infer.py first: {pred_path}")
        pred = (pred_data["prob"] > threshold).astype(np.uint8)
        label = np.load(label_path)["label"]
        if pred.shape != label.shape:
            label = center_crop_to_shape(label, pred.shape)
        if largest_cc:
            pred = largest_connected_component(pred)
        rows.append(compute_binary_metrics(pred, label))
    return rows


def summarize(rows: list[dict]) -> dict:
    metric_names = rows[0].keys()
    return {metric: float(np.mean([row[metric] for row in rows])) for metric in metric_names}


def main() -> None:
    args = parse_args()
    base_config = load_json(args.config, resolve_base=ROOT)
    thresholds = iter_thresholds(args.start, args.end, args.step)

    if args.num_folds is not None:
        fold_indices = list(range(args.num_folds))
    elif args.fold is not None:
        fold_indices = [args.fold]
    else:
        fold_indices = [None]

    output_rows = []
    for threshold in thresholds:
        all_rows = []
        for fold in fold_indices:
            config = apply_fold_config(base_config, fold)
            rows = collect_rows_for_config(config, args.split, threshold, args.largest_cc)
            all_rows.extend(rows)
        summary = summarize(all_rows)
        output_rows.append({"threshold": threshold, **summary})

    best = max(output_rows, key=lambda row: row["dice"])
    output_dir = Path(base_config["run_dir"]) / "threshold_sweep"
    output_dir.mkdir(parents=True, exist_ok=True)
    suffix = args.split
    if args.num_folds is not None:
        suffix += f"_{args.num_folds}fold"
    elif args.fold is not None:
        suffix += f"_fold{args.fold}"
    if args.largest_cc:
        suffix += "_largestcc"

    csv_path = output_dir / f"{suffix}.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(output_rows[0].keys()))
        writer.writeheader()
        writer.writerows(output_rows)

    summary_path = output_dir / f"{suffix}_best.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump({"best": best, "largest_cc": args.largest_cc}, f, indent=2, ensure_ascii=False)

    print(f"Best threshold: {best['threshold']:.4f}")
    print(f"dice={best['dice']:.4f} iou={best['iou']:.4f} precision={best['precision']:.4f} recall={best['recall']:.4f}")
    print(f"Saved sweep to {csv_path}")


if __name__ == "__main__":
    main()
