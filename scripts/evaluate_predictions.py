import argparse
import csv
import json
import sys
from collections import deque
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
DEPS = ROOT / ".deps"
if DEPS.exists() and str(DEPS) not in sys.path:
    sys.path.insert(0, str(DEPS))
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import numpy as np
from scipy import ndimage

from sam2d3d.utils.config import load_json


def center_crop_to_shape(array: np.ndarray, target_shape: tuple[int, int, int]) -> np.ndarray:
    if array.shape == target_shape:
        return array

    starts = []
    slices = []
    for dim, target in zip(array.shape, target_shape):
        if target > dim:
            raise ValueError(f"Cannot crop shape {array.shape} to larger target shape {target_shape}")
        start = (dim - target) // 2
        starts.append(start)
        slices.append(slice(start, start + target))
    return array[tuple(slices)]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate saved predictions against processed labels.")
    parser.add_argument("--config", type=str, required=True, help="Path to config json.")
    parser.add_argument("--split", type=str, default="test", choices=["train", "val", "test"])
    parser.add_argument("--fold", type=int, default=None, help="Optional cross-validation fold index.")
    parser.add_argument("--threshold", type=float, default=0.5, help="Probability threshold when prob is available.")
    parser.add_argument("--largest-cc", action="store_true", help="Keep only the largest 3D connected component.")
    parser.add_argument(
        "--pred-dir",
        type=str,
        default=None,
        help="Prediction directory. Defaults to <run_dir>/predictions_<split>.",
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


def largest_connected_component(mask: np.ndarray) -> np.ndarray:
    mask = mask.astype(bool)
    if not mask.any():
        return mask.astype(np.uint8)

    h, w, d = mask.shape
    flat = mask.ravel()
    visited = np.zeros(flat.shape, dtype=bool)
    best_component: List[int] = []
    plane = w * d

    positive_indices = np.flatnonzero(flat)
    for start in positive_indices:
        if visited[start]:
            continue
        component = []
        queue = deque([int(start)])
        visited[start] = True

        while queue:
            idx = queue.popleft()
            component.append(idx)
            i, rem = divmod(idx, plane)
            j, k = divmod(rem, d)

            neighbors = []
            if i > 0:
                neighbors.append(idx - plane)
            if i < h - 1:
                neighbors.append(idx + plane)
            if j > 0:
                neighbors.append(idx - d)
            if j < w - 1:
                neighbors.append(idx + d)
            if k > 0:
                neighbors.append(idx - 1)
            if k < d - 1:
                neighbors.append(idx + 1)

            for nxt in neighbors:
                if flat[nxt] and not visited[nxt]:
                    visited[nxt] = True
                    queue.append(nxt)

        if len(component) > len(best_component):
            best_component = component

    output = np.zeros_like(flat, dtype=np.uint8)
    output[np.asarray(best_component, dtype=np.int64)] = 1
    return output.reshape(mask.shape)


def surface_distances_mm(pred: np.ndarray, label: np.ndarray, spacing_hwd) -> tuple[float, float]:
    """Symmetric HD95 and ASD in physical space."""
    pred, label = pred.astype(bool), label.astype(bool)
    if not pred.any() and not label.any():
        return 0.0, 0.0
    if not pred.any() or not label.any():
        return float("inf"), float("inf")
    structure = ndimage.generate_binary_structure(3, 1)
    pred_surface = np.logical_xor(pred, ndimage.binary_erosion(pred, structure=structure, border_value=0))
    label_surface = np.logical_xor(label, ndimage.binary_erosion(label, structure=structure, border_value=0))
    dt_pred = ndimage.distance_transform_edt(~pred_surface, sampling=spacing_hwd)
    dt_label = ndimage.distance_transform_edt(~label_surface, sampling=spacing_hwd)
    distances = np.concatenate([dt_label[pred_surface], dt_pred[label_surface]])
    return float(np.percentile(distances, 95)), float(np.mean(distances))


def load_spacing_hwd(config: dict, case_id: str) -> tuple[float, float, float]:
    configured = config.get("target_spacing_hwd")
    if configured is not None:
        return tuple(float(v) for v in configured)
    metadata_path = Path(config["processed_root"]) / "metadata" / "dataset.json"
    if metadata_path.exists():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        xyz = metadata.get("target_spacing")
        if xyz is not None:
            return float(xyz[0]), float(xyz[1]), float(xyz[2])
    properties_path = Path(config.get("nnunet_data_root", ".")) / f"{case_id}.pkl"
    if properties_path.exists():
        import pickle
        with open(properties_path, "rb") as f:
            properties = pickle.load(f)
        spacing = properties.get("spacing") or properties.get("target_spacing")
        if spacing is not None:
            # Arrays are transposed from nnU-Net (C,D,H,W) to (H,W,D).
            return float(spacing[1]), float(spacing[2]), float(spacing[0])
    raise ValueError(f"Physical spacing unavailable for {case_id}; set target_spacing_hwd in the config")

def compute_binary_metrics(pred: np.ndarray, label: np.ndarray) -> Dict[str, float]:
    pred = pred.astype(bool)
    label = label.astype(bool)

    tp = float(np.logical_and(pred, label).sum())
    fp = float(np.logical_and(pred, np.logical_not(label)).sum())
    fn = float(np.logical_and(np.logical_not(pred), label).sum())
    tn = float(np.logical_and(np.logical_not(pred), np.logical_not(label)).sum())

    dice = (2.0 * tp) / max(2.0 * tp + fp + fn, 1.0)
    iou = tp / max(tp + fp + fn, 1.0)
    precision = tp / max(tp + fp, 1.0)
    recall = tp / max(tp + fn, 1.0)
    specificity = tn / max(tn + fp, 1.0)
    volume_error = abs(float(pred.sum()) - float(label.sum())) / max(float(label.sum()), 1.0)

    return {
        "dice": float(dice),
        "iou": float(iou),
        "precision": float(precision),
        "recall": float(recall),
        "specificity": float(specificity),
        "volume_error": float(volume_error),
        "pred_voxels": float(pred.sum()),
        "label_voxels": float(label.sum()),
    }


def main() -> None:
    args = parse_args()
    config = load_json(args.config, resolve_base=ROOT)
    config = apply_fold_config(config, args.fold)

    run_dir = Path(config["run_dir"])
    pred_dir = Path(args.pred_dir) if args.pred_dir else run_dir / f"predictions_{args.split}"
    label_dir = Path(config["processed_root"]) / "labels"
    split_json = Path(config["split_json"])

    case_ids = load_case_ids(split_json, args.split)
    metrics_rows = []

    for case_id in case_ids:
        pred_path = pred_dir / f"{case_id}.npz"
        label_path = label_dir / f"{case_id}.npz"
        if not pred_path.exists():
            raise FileNotFoundError(f"Missing prediction for case {case_id}: {pred_path}")
        if config.get("dataset_format", "processed") != "nnunet_npz" and not label_path.exists():
            raise FileNotFoundError(f"Missing label for case {case_id}: {label_path}")

        pred_data = np.load(pred_path)
        if "prob" in pred_data:
            pred = (pred_data["prob"] > args.threshold).astype(np.uint8)
        else:
            pred = pred_data["pred"].astype(np.uint8)
        valid_mask = None
        if config.get("dataset_format", "processed") == "nnunet_npz":
            data = np.load(Path(config["nnunet_data_root"]) / f"{case_id}.npz")["data"]
            raw_label = np.transpose(data[1], (1, 2, 0))
            label = (raw_label > 0).astype(np.uint8)
            valid_mask = (raw_label >= 0).astype(np.uint8)
        else:
            label = np.load(label_path)["label"]
        if pred.shape != label.shape:
            label = center_crop_to_shape(label, pred.shape)
        if pred.shape != label.shape:
            raise ValueError(f"Shape mismatch for {case_id}: pred {pred.shape} vs label {label.shape}")
        if args.largest_cc:
            pred = largest_connected_component(pred)
        if valid_mask is not None:
            pred = pred * valid_mask
            label = label * valid_mask

        spacing_hwd = load_spacing_hwd(config, case_id)
        hd95, asd = surface_distances_mm(pred, label, spacing_hwd)
        row = {"case_id": case_id, **compute_binary_metrics(pred, label), "hd95_mm": hd95, "asd_mm": asd}
        metrics_rows.append(row)

    metric_names = [key for key in metrics_rows[0].keys() if key != "case_id"]
    mean_metrics = {
        metric: float(np.mean([row[metric] for row in metrics_rows])) for metric in metric_names
    }
    std_metrics = {
        metric: float(np.std([row[metric] for row in metrics_rows])) for metric in metric_names
    }

    metrics_name = "metrics"
    if args.largest_cc or abs(args.threshold - 0.5) > 1e-8:
        threshold_tag = str(args.threshold).replace(".", "p")
        metrics_name = f"metrics_thr{threshold_tag}"
        if args.largest_cc:
            metrics_name += "_largestcc"
    metrics_dir = pred_dir / metrics_name
    metrics_dir.mkdir(parents=True, exist_ok=True)

    with open(metrics_dir / "per_case_metrics.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["case_id", *metric_names])
        writer.writeheader()
        writer.writerows(metrics_rows)

    summary = {
        "split": args.split,
        "prediction_dir": str(pred_dir),
        "num_cases": len(metrics_rows),
        "threshold": args.threshold,
        "largest_cc": args.largest_cc,
        "mean": mean_metrics,
        "std": std_metrics,
    }
    with open(metrics_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"Evaluated {len(metrics_rows)} cases from {pred_dir}")
    for metric in ("dice", "iou", "hd95_mm", "asd_mm", "precision", "recall", "specificity", "volume_error"):
        print(f"{metric}: mean={mean_metrics[metric]:.4f} std={std_metrics[metric]:.4f}")


if __name__ == "__main__":
    main()


