import argparse
import json
import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEPS = ROOT / ".deps"
if DEPS.exists() and str(DEPS) not in sys.path:
    sys.path.insert(0, str(DEPS))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert nnU-Net splits_final.pkl to project fold json files.")
    parser.add_argument("--splits", type=str, default="splits_final.pkl", help="Path to splits_final.pkl.")
    parser.add_argument("--output-dir", type=str, default="processed/splits/renal_nnunet_5fold")
    return parser.parse_args()


def to_str_list(values) -> list[str]:
    return [str(value) for value in values]


def main() -> None:
    args = parse_args()
    splits_path = Path(args.splits)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    with splits_path.open("rb") as f:
        splits = pickle.load(f)

    summary = {"num_folds": len(splits), "folds": []}
    for fold_idx, split in enumerate(splits):
        train_ids = to_str_list(split["train"])
        val_ids = to_str_list(split["val"])
        fold_json = {
            "train": train_ids,
            "val": val_ids,
            "test": val_ids,
            "unlabeled": [],
        }
        fold_path = output_dir / f"fold_{fold_idx}.json"
        with fold_path.open("w", encoding="utf-8") as f:
            json.dump(fold_json, f, indent=2, ensure_ascii=False)
        summary["folds"].append(
            {
                "fold": fold_idx,
                "train": len(train_ids),
                "val": len(val_ids),
                "test": len(val_ids),
                "path": str(fold_path),
            }
        )

    with (output_dir / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"Converted {len(splits)} folds to {output_dir}")
    for item in summary["folds"]:
        print(f"fold {item['fold']}: train={item['train']} val/test={item['val']}")


if __name__ == "__main__":
    main()
