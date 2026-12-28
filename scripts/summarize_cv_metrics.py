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

from sam2d3d.utils.config import load_json
from sam2d3d.utils.metric_summary import describe, print_metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize cross-validation metrics.")
    parser.add_argument("--config", type=str, required=True, help="Path to config json.")
    parser.add_argument("--num-folds", type=int, default=5, help="Number of folds.")
    parser.add_argument("--split", type=str, default="test", choices=["train", "val", "test"])
    parser.add_argument("--ddof", type=int, choices=[0, 1], default=1,
                        help="SD denominator: n-1 (1, default) or n (0).")
    parser.add_argument("--unit", choices=["fold", "case"], default="fold",
                        help="Equal weight per fold mean or per case row.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_json(args.config, resolve_base=ROOT)
    run_root = Path(config["run_dir"])

    rows = []
    folds = []
    for fold in range(args.num_folds):
        csv_path = run_root / f"fold_{fold}" / f"predictions_{args.split}" / "metrics" / "per_case_metrics.csv"
        if not csv_path.exists():
            raise FileNotFoundError(f"Missing fold metrics: {csv_path}")
        start = len(rows)
        with open(csv_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                metric_row = {"fold": fold, "case_id": row["case_id"]}
                for key, value in row.items():
                    if key != "case_id":
                        metric_row[key] = float(value)
                rows.append(metric_row)

        if len(rows) == start:
            raise ValueError(f"Empty fold: {csv_path}")
        metric_names = [key for key in rows[0] if key not in {"fold", "case_id"}]
        folds.append({"fold": fold, "num_cases": len(rows) - start,
                      **describe(rows[start:], metric_names, args.ddof)})

    if not folds:
        raise ValueError("At least one fold is required")
    units = [fold["mean"] for fold in folds] if args.unit == "fold" else rows
    summary = {
        "num_cases": len(rows),
        "num_folds": args.num_folds,
        "split": args.split,
        "unit": args.unit,
        "per_fold": folds,
        **describe(units, metric_names, args.ddof),
    }

    output_dir = run_root / "cv_summary"
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(output_dir / f"{args.split}_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False, allow_nan=False)

    with open(output_dir / f"{args.split}_all_cases.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["fold", "case_id", *metric_names])
        writer.writeheader()
        writer.writerows(rows)

    print(f"unit={args.unit} ddof={args.ddof}")
    print(f"Summarized {len(rows)} cases across {args.num_folds} folds")
    print_metrics(summary)


if __name__ == "__main__":
    main()
