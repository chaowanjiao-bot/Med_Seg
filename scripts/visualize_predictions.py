import argparse
import json
import sys
from pathlib import Path
from typing import List, Tuple

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
DEPS = ROOT / ".deps"
if DEPS.exists() and str(DEPS) not in sys.path:
    sys.path.insert(0, str(DEPS))
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import numpy as np

from evaluate_predictions import largest_connected_component
from sam2d3d.utils.config import load_json

try:
    from PIL import Image
except ImportError:  # pragma: no cover - optional dependency
    Image = None


def center_crop_to_shape(array: np.ndarray, target_shape: tuple[int, int, int]) -> np.ndarray:
    if array.shape == target_shape:
        return array

    slices = []
    for dim, target in zip(array.shape, target_shape):
        if target > dim:
            raise ValueError(f"Cannot crop shape {array.shape} to larger target shape {target_shape}")
        start = (dim - target) // 2
        slices.append(slice(start, start + target))
    return array[tuple(slices)]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Visualize CT, label, and prediction overlays.")
    parser.add_argument("--config", type=str, required=True, help="Path to config json.")
    parser.add_argument("--split", type=str, default="test", choices=["train", "val", "test"])
    parser.add_argument("--fold", type=int, default=None, help="Optional cross-validation fold index.")
    parser.add_argument(
        "--pred-dir",
        type=str,
        default=None,
        help="Prediction directory. Defaults to <run_dir>/predictions_<split>.",
    )
    parser.add_argument("--max-cases", type=int, default=10, help="Maximum number of cases to visualize.")
    parser.add_argument("--threshold", type=float, default=0.5, help="Probability threshold when prob is available.")
    parser.add_argument("--largest-cc", action="store_true", help="Keep only the largest 3D connected component.")
    parser.add_argument(
        "--slice-mode",
        type=str,
        default="best",
        choices=["best", "center"],
        help="Use the label-richest slice or the center slice.",
    )
    return parser.parse_args()


def apply_fold_config(config: dict, fold: int | None) -> dict:
    if fold is None:
        return config
    cv_split_dir = Path(config.get("cv_split_dir", ""))
    fold_split = cv_split_dir / f"fold_{fold}.json"
    if not fold_split.exists():
        raise FileNotFoundError(f"Fold split does not exist: {fold_split}")
    config = dict(config)
    config["fold"] = fold
    config["split_json"] = str(fold_split)
    config["run_dir"] = str(Path(config["run_dir"]) / f"fold_{fold}")
    return config


def load_case_ids(split_json: Path, split: str) -> List[str]:
    with open(split_json, "r", encoding="utf-8") as f:
        split_info = json.load(f)
    return list(split_info[split])


def normalize_to_uint8(image: np.ndarray) -> np.ndarray:
    low = float(np.percentile(image, 1.0))
    high = float(np.percentile(image, 99.0))
    image = np.clip(image, low, high)
    image = (image - low) / max(high - low, 1e-6)
    return (image * 255.0).astype(np.uint8)


def choose_slice(label: np.ndarray, mode: str) -> int:
    depth = label.shape[2]
    if mode == "center":
        return depth // 2
    foreground_per_slice = label.sum(axis=(0, 1))
    if float(foreground_per_slice.max()) == 0.0:
        return depth // 2
    return int(np.argmax(foreground_per_slice))


def overlay_mask(base_gray: np.ndarray, mask: np.ndarray, color: Tuple[int, int, int], alpha: float = 0.45) -> np.ndarray:
    rgb = np.stack([base_gray, base_gray, base_gray], axis=-1).astype(np.float32)
    color_arr = np.asarray(color, dtype=np.float32)
    overlay_region = mask.astype(bool)
    rgb[overlay_region] = (1.0 - alpha) * rgb[overlay_region] + alpha * color_arr
    return np.clip(rgb, 0, 255).astype(np.uint8)


def build_panel(image_slice: np.ndarray, label_slice: np.ndarray, pred_slice: np.ndarray) -> np.ndarray:
    base = normalize_to_uint8(image_slice)
    base_rgb = np.stack([base, base, base], axis=-1)
    gt_overlay = overlay_mask(base, label_slice, color=(0, 255, 0))
    pred_overlay = overlay_mask(base, pred_slice, color=(255, 0, 0))

    # Yellow indicates the overlap between prediction and annotation.
    overlap = np.logical_and(label_slice > 0, pred_slice > 0)
    if overlap.any():
        pred_overlay[overlap] = np.asarray([255, 255, 0], dtype=np.uint8)
        gt_overlay[overlap] = np.asarray([255, 255, 0], dtype=np.uint8)

    separator = np.full((base.shape[0], 8, 3), 255, dtype=np.uint8)
    return np.concatenate([base_rgb, separator, gt_overlay, separator, pred_overlay], axis=1)


def save_image(path: Path, image: np.ndarray) -> None:
    if Image is not None:
        Image.fromarray(image).save(path.with_suffix(".png"))
        return

    ppm_path = path.with_suffix(".ppm")
    height, width, _ = image.shape
    with open(ppm_path, "wb") as f:
        f.write(f"P6\n{width} {height}\n255\n".encode("ascii"))
        f.write(image.tobytes())


def main() -> None:
    args = parse_args()
    config = load_json(args.config, resolve_base=ROOT)
    config = apply_fold_config(config, args.fold)

    run_dir = Path(config["run_dir"])
    pred_dir = Path(args.pred_dir) if args.pred_dir else run_dir / f"predictions_{args.split}"
    processed_root = Path(config["processed_root"])
    image_dir = processed_root / "images"
    label_dir = processed_root / "labels"
    split_json = Path(config["split_json"])
    vis_dir = pred_dir / "visualizations"
    vis_dir.mkdir(parents=True, exist_ok=True)

    case_ids = load_case_ids(split_json, args.split)[: args.max_cases]

    saved_paths = []
    for case_id in case_ids:
        image_path = image_dir / f"{case_id}.npz"
        pred_path = pred_dir / f"{case_id}.npz"
        label_path = label_dir / f"{case_id}.npz"

        if not image_path.exists() or not pred_path.exists():
            raise FileNotFoundError(f"Missing image or prediction for case {case_id}")

        image = np.load(image_path)["image"]
        pred_data = np.load(pred_path)
        if "prob" in pred_data:
            pred = (pred_data["prob"] > args.threshold).astype(np.uint8)
        else:
            pred = pred_data["pred"]
        if args.largest_cc:
            pred = largest_connected_component(pred)
        label = np.load(label_path)["label"] if label_path.exists() else np.zeros_like(pred)

        if image.shape != pred.shape:
            image = center_crop_to_shape(image, pred.shape)
        if label.shape != pred.shape:
            label = center_crop_to_shape(label, pred.shape)
        if not (image.shape == pred.shape == label.shape):
            raise ValueError(
                f"Shape mismatch for {case_id}: image={image.shape}, pred={pred.shape}, label={label.shape}"
            )

        slice_idx = choose_slice(label, args.slice_mode)
        panel = build_panel(image[:, :, slice_idx], label[:, :, slice_idx], pred[:, :, slice_idx])

        out_base = vis_dir / f"{case_id}_slice{slice_idx:03d}"
        save_image(out_base, panel)
        saved_paths.append(str(out_base.with_suffix(".png" if Image is not None else ".ppm")))

    summary = {
        "split": args.split,
        "visualization_dir": str(vis_dir),
        "slice_mode": args.slice_mode,
        "threshold": args.threshold,
        "largest_cc": args.largest_cc,
        "saved_files": saved_paths,
    }
    with open(vis_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"Saved {len(saved_paths)} visualizations to {vis_dir}")


if __name__ == "__main__":
    main()
