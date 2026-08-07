import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
DEPS = ROOT / ".deps"
if DEPS.exists() and str(DEPS) not in sys.path:
    sys.path.insert(0, str(DEPS))
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import numpy as np

from sam2d3d.utils.config import load_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize cross-validation metrics.")
    parser.add_argument("--config", type=str, required=True, help="Path to config json.")
    parser.add_argument("--num-folds", type=int, default=5, help="Number of folds.")
    parser.add_argument("--split", type=str, default="test", choices=["train", "val", "test"])
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_json(args.config, resolve_base=ROOT)
    run_root = Path(config["run_dir"])

    rows = []
    for fold in range(args.num_folds):
        csv_path = run_root / f"fold_{fold}" / f"predictions_{args.split}" / "metrics" / "per_case_metrics.csv"
        if not csv_path.exists():
            raise FileNotFoundError(f"Missing fold metrics: {csv_path}")
        with open(csv_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                metric_row = {"fold": fold, "case_id": row["case_id"]}
                for key, value in row.items():
                    if key != "case_id":
                        metric_row[key] = float(value)
                rows.append(metric_row)

    metric_names = [key for key in rows[0].keys() if key not in {"fold", "case_id"}]
    summary = {
        "num_cases": len(rows),
        "num_folds": args.num_folds,
        "split": args.split,
        "mean": {metric: float(np.mean([row[metric] for row in rows])) for metric in metric_names},
        "std": {metric: float(np.std([row[metric] for row in rows])) for metric in metric_names},
    }

    output_dir = run_root / "cv_summary"
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(output_dir / f"{args.split}_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    with open(output_dir / f"{args.split}_all_cases.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["fold", "case_id", *metric_names])
        writer.writeheader()
        writer.writerows(rows)

    print(f"Summarized {len(rows)} cases across {args.num_folds} folds")
    for metric in ("dice", "iou", "precision", "recall", "specificity", "volume_error"):
        print(f"{metric}: mean={summary['mean'][metric]:.4f} std={summary['std'][metric]:.4f}")


if __name__ == "__main__":
    main()
