import argparse
import subprocess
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run full-volume inference, evaluation, and CV summary for all folds.")
    parser.add_argument("--config", type=str, required=True, help="Path to config json.")
    parser.add_argument("--num-folds", type=int, default=5, help="Number of folds.")
    parser.add_argument("--split", type=str, default="test", choices=["train", "val", "test"])
    parser.add_argument("--checkpoint-name", type=str, default="best.pt", choices=["best.pt", "last.pt"])
    parser.add_argument("--overlap", type=float, default=0.5)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--largest-cc", action="store_true", help="Apply largest connected component during evaluation.")
    parser.add_argument("--skip-infer", action="store_true", help="Only evaluate and summarize existing predictions.")
    parser.add_argument("--skip-eval", action="store_true", help="Only infer and summarize existing metrics.")
    parser.add_argument("--python", type=str, default=sys.executable, help="Python executable used to launch scripts.")
    return parser.parse_args()


def run_command(command: list[str]) -> None:
    print("\n" + " ".join(command), flush=True)
    subprocess.run(command, cwd=ROOT, check=True)


def main() -> None:
    args = parse_args()
    config = load_json(args.config, resolve_base=ROOT)
    run_root = Path(config["run_dir"])
    config_path = str(Path(args.config))

    for fold in range(args.num_folds):
        checkpoint = run_root / f"fold_{fold}" / args.checkpoint_name
        if not args.skip_infer:
            if not checkpoint.exists():
                raise FileNotFoundError(f"Missing checkpoint for fold {fold}: {checkpoint}")
            run_command(
                [
                    args.python,
                    "scripts/infer.py",
                    "--config",
                    config_path,
                    "--fold",
                    str(fold),
                    "--checkpoint",
                    str(checkpoint),
                    "--split",
                    args.split,
                    "--overlap",
                    str(args.overlap),
                    "--threshold",
                    str(args.threshold),
                ]
            )

        if not args.skip_eval:
            command = [
                args.python,
                "scripts/evaluate_predictions.py",
                "--config",
                config_path,
                "--fold",
                str(fold),
                "--split",
                args.split,
                "--threshold",
                str(args.threshold),
            ]
            if args.largest_cc:
                command.append("--largest-cc")
            run_command(command)

    run_command(
        [
            args.python,
            "scripts/summarize_cv_metrics.py",
            "--config",
            config_path,
            "--num-folds",
            str(args.num_folds),
            "--split",
            args.split,
        ]
    )


if __name__ == "__main__":
    main()
