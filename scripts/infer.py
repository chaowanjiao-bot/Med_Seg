import argparse
import json
import sys
from pathlib import Path
from typing import List

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
DEPS = ROOT / ".deps"
if DEPS.exists() and str(DEPS) not in sys.path:
    sys.path.insert(0, str(DEPS))
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import numpy as np
import torch
from tqdm import tqdm

from sam2d3d.models.factory import build_model_from_config
from sam2d3d.utils.config import get_gpu_ids, load_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Inference for SAM2D-3D prior fusion network.")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--split", type=str, default="test", choices=["train", "val", "test"])
    parser.add_argument("--overlap", type=float, default=0.5, help="Sliding window overlap ratio in [0, 1).")
    parser.add_argument("--threshold", type=float, default=0.5, help="Probability threshold for saved binary masks.")
    parser.add_argument("--fold", type=int, default=None, help="Optional cross-validation fold index.")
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


def compute_start_indices(size: int, patch: int, overlap: float) -> List[int]:
    if patch >= size:
        return [0]
    stride = max(1, int(round(patch * (1.0 - overlap))))
    starts = list(range(0, max(size - patch, 0) + 1, stride))
    if starts[-1] != size - patch:
        starts.append(size - patch)
    return starts


def pad_volume_to_patch(volume: np.ndarray, patch_shape_hwd: tuple[int, int, int]) -> tuple[np.ndarray, tuple[int, int, int]]:
    h, w, d = volume.shape
    ph, pw, pd = patch_shape_hwd
    target_h = max(h, ph)
    target_w = max(w, pw)
    target_d = max(d, pd)

    pad_h = target_h - h
    pad_w = target_w - w
    pad_d = target_d - d

    if pad_h == 0 and pad_w == 0 and pad_d == 0:
        return volume, (h, w, d)

    padded = np.pad(
        volume,
        (
            (pad_h // 2, pad_h - pad_h // 2),
            (pad_w // 2, pad_w - pad_w // 2),
            (pad_d // 2, pad_d - pad_d // 2),
        ),
        mode="constant",
    )
    return padded, (h, w, d)


def crop_back_to_shape(volume: np.ndarray, original_shape: tuple[int, int, int]) -> np.ndarray:
    h, w, d = volume.shape
    oh, ow, od = original_shape
    start_h = (h - oh) // 2
    start_w = (w - ow) // 2
    start_d = (d - od) // 2
    return volume[start_h : start_h + oh, start_w : start_w + ow, start_d : start_d + od]


def sliding_window_predict_proba(
    model: torch.nn.Module,
    image_np: np.ndarray,
    patch_size_dhw: tuple[int, int, int],
    overlap: float,
    device: torch.device,
) -> np.ndarray:
    patch_shape_hwd = patch_size_dhw[::-1]
    padded_image, original_shape = pad_volume_to_patch(image_np, patch_shape_hwd)
    h, w, d = padded_image.shape
    ph, pw, pd = patch_shape_hwd

    starts_h = compute_start_indices(h, ph, overlap)
    starts_w = compute_start_indices(w, pw, overlap)
    starts_d = compute_start_indices(d, pd, overlap)

    logits_sum = np.zeros((h, w, d), dtype=np.float32)
    logits_count = np.zeros((h, w, d), dtype=np.float32)

    for sh in starts_h:
        for sw in starts_w:
            for sd in starts_d:
                patch = padded_image[sh : sh + ph, sw : sw + pw, sd : sd + pd].astype(np.float32)
                patch_tensor = torch.from_numpy(patch).permute(2, 0, 1).unsqueeze(0).unsqueeze(0).to(device)
                with torch.no_grad():
                    output = model(patch_tensor)
                    logits_patch = output["logits"].squeeze(0).squeeze(0).permute(1, 2, 0).cpu().numpy()
                logits_sum[sh : sh + ph, sw : sw + pw, sd : sd + pd] += logits_patch
                logits_count[sh : sh + ph, sw : sw + pw, sd : sd + pd] += 1.0

    logits_avg = logits_sum / np.maximum(logits_count, 1e-6)
    probs = 1.0 / (1.0 + np.exp(-logits_avg))
    return crop_back_to_shape(probs.astype(np.float32), original_shape)


def sliding_window_inference(
    model: torch.nn.Module,
    image_np: np.ndarray,
    patch_size_dhw: tuple[int, int, int],
    overlap: float,
    device: torch.device,
    threshold: float = 0.5,
) -> np.ndarray:
    probs = sliding_window_predict_proba(model, image_np, patch_size_dhw, overlap, device)
    return (probs > threshold).astype(np.uint8)


def main() -> None:
    args = parse_args()
    config = load_json(args.config, resolve_base=ROOT)
    config = apply_fold_config(config, args.fold)
    requested_gpu_ids = get_gpu_ids(config)
    if torch.cuda.is_available():
        valid_gpu_ids = [gpu_id for gpu_id in requested_gpu_ids if 0 <= gpu_id < torch.cuda.device_count()]
        device = torch.device(f"cuda:{valid_gpu_ids[0]}") if valid_gpu_ids else torch.device("cuda:0")
    else:
        device = torch.device("cpu")
    run_dir = Path(config["run_dir"])
    pred_dir = run_dir / f"predictions_{args.split}"
    pred_dir.mkdir(parents=True, exist_ok=True)
    patch_size = tuple(
        config.get(
            "test_patch_size",
            config.get("val_patch_size", config.get("train_patch_size", config["patch_size"])),
        )
    )
    processed_root = Path(config["processed_root"])
    case_ids = load_case_ids(Path(config["split_json"]), args.split)

    checkpoint = torch.load(args.checkpoint, map_location=device)
    model = build_model_from_config(config).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()

    for case_id in tqdm(case_ids, desc=f"Infer {args.split}"):
        if config.get("dataset_format", "processed") == "nnunet_npz":
            data = np.load(Path(config["nnunet_data_root"]) / f"{case_id}.npz")["data"].astype(np.float32)
            image_np = np.transpose(data[0], (1, 2, 0))
        else:
            image_np = np.load(processed_root / "images" / f"{case_id}.npz")["image"].astype(np.float32)
        prob_np = sliding_window_predict_proba(
            model=model,
            image_np=image_np,
            patch_size_dhw=patch_size,
            overlap=args.overlap,
            device=device,
        )
        pred_mask = (prob_np > args.threshold).astype(np.uint8)
        np.savez_compressed(pred_dir / f"{case_id}.npz", pred=pred_mask, prob=prob_np)

    summary = {
        "checkpoint": args.checkpoint,
        "split": args.split,
        "prediction_dir": str(pred_dir),
        "patch_size": list(patch_size),
        "overlap": args.overlap,
        "threshold": args.threshold,
        "mode": "sliding_window_full_volume",
        "fold": args.fold,
    }
    with open(pred_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
