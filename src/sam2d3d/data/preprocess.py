import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm


def load_nifti(path: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    img = nib.load(str(path))
    arr = img.get_fdata(dtype=np.float32)
    spacing = np.asarray(img.header.get_zooms()[:3], dtype=np.float32)
    affine = np.asarray(img.affine, dtype=np.float32)
    return arr, spacing, affine


def clip_and_normalize(image: np.ndarray, window: Tuple[float, float]) -> np.ndarray:
    low, high = window
    image = np.clip(image, low, high)
    mean = float(image.mean())
    std = float(image.std()) + 1e-6
    return (image - mean) / std


def _to_torch_volume(array: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0).unsqueeze(0).float()


def _from_torch_volume(tensor: torch.Tensor) -> np.ndarray:
    return tensor.squeeze(0).squeeze(0).permute(1, 2, 0).cpu().numpy()


def resample_volume(
    array: np.ndarray,
    current_spacing: np.ndarray,
    target_spacing: np.ndarray,
    is_label: bool,
) -> np.ndarray:
    scale = current_spacing / target_spacing
    output_shape = np.maximum(1, np.round(np.asarray(array.shape) * scale).astype(int))
    tensor = _to_torch_volume(array)
    mode = "nearest" if is_label else "trilinear"
    resampled = F.interpolate(
        tensor,
        size=tuple(int(x) for x in output_shape[::-1]),
        mode=mode,
        align_corners=False if mode == "trilinear" else None,
    )
    return _from_torch_volume(resampled)


def compute_target_spacing(image_paths: List[Path]) -> List[float]:
    spacings = []
    for path in image_paths:
        img = nib.load(str(path))
        spacings.append(np.asarray(img.header.get_zooms()[:3], dtype=np.float32))
    median_spacing = np.median(np.stack(spacings, axis=0), axis=0)
    return [round(float(v), 3) for v in median_spacing]


def discover_dataset(root: Path) -> Dict[str, List[Dict[str, Optional[Path]]]]:
    labeled_images_dir = root / "30例有标签"
    labels_dir = root / "30例标注"
    unlabeled_dir = root / "100例无标签"

    labeled = []
    for image_path in sorted(labeled_images_dir.glob("Renal_*_0000.nii.gz")):
        case_id = image_path.name.replace("_0000.nii.gz", "")
        label_path = labels_dir / f"{case_id}.nii.gz"
        labeled.append({"case_id": case_id, "image": image_path, "label": label_path})

    unlabeled = []
    for image_path in sorted(unlabeled_dir.glob("*.nii.gz")):
        case_id = image_path.name.replace("_0000.nii.gz", "")
        unlabeled.append({"case_id": case_id, "image": image_path, "label": None})

    return {"labeled": labeled, "unlabeled": unlabeled}


def create_split(case_ids: List[str]) -> Dict[str, List[str]]:
    case_ids = sorted(case_ids)
    n_total = len(case_ids)
    n_train = max(1, int(round(n_total * 0.8)))
    n_val = max(1, int(round(n_total * 0.1)))
    train_ids = case_ids[:n_train]
    val_ids = case_ids[n_train : n_train + n_val]
    test_ids = case_ids[n_train + n_val :]
    if not test_ids:
        test_ids = val_ids[-1:]
        val_ids = val_ids[:-1] or train_ids[-1:]
    return {"train": train_ids, "val": val_ids, "test": test_ids}


def preprocess_case(
    image_path: Path,
    output_image_path: Path,
    target_spacing: np.ndarray,
    window: Tuple[float, float],
    label_path: Optional[Path] = None,
    output_label_path: Optional[Path] = None,
) -> Dict[str, object]:
    image, spacing, affine = load_nifti(image_path)
    image = clip_and_normalize(image, window)
    image = resample_volume(image, spacing, target_spacing, is_label=False).astype(np.float32)

    label_meta: Dict[str, object] = {"has_label": False}
    if label_path is not None and output_label_path is not None:
        label, _, _ = load_nifti(label_path)
        label = np.rint(label).astype(np.uint8)
        label = resample_volume(label.astype(np.float32), spacing, target_spacing, is_label=True)
        label = np.rint(label).astype(np.uint8)
        output_label_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(output_label_path, label=label)
        label_meta = {"has_label": True, "label_path": str(output_label_path)}

    output_image_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_image_path, image=image)

    return {
        "image_path": str(output_image_path),
        "original_spacing": spacing.tolist(),
        "target_spacing": target_spacing.tolist(),
        "processed_shape": list(image.shape),
        "affine": affine.tolist(),
        **label_meta,
    }


def prepare_dataset(
    root: Path,
    output_root: Path,
    target_spacing: Optional[List[float]],
    window: Tuple[float, float],
) -> Dict[str, object]:
    discovered = discover_dataset(root)
    labeled_cases = discovered["labeled"]
    unlabeled_cases = discovered["unlabeled"]

    if target_spacing is None:
        target_spacing = compute_target_spacing([case["image"] for case in labeled_cases])

    target_spacing_np = np.asarray(target_spacing, dtype=np.float32)
    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "images").mkdir(parents=True, exist_ok=True)
    (output_root / "labels").mkdir(parents=True, exist_ok=True)
    (output_root / "metadata").mkdir(parents=True, exist_ok=True)
    (output_root / "splits").mkdir(parents=True, exist_ok=True)

    metadata: Dict[str, object] = {
        "target_spacing": target_spacing,
        "window": list(window),
        "labeled": {},
        "unlabeled": {},
    }

    for case in tqdm(labeled_cases, desc="Preprocess labeled"):
        case_id = str(case["case_id"])
        case_meta = preprocess_case(
            image_path=case["image"],
            output_image_path=output_root / "images" / f"{case_id}.npz",
            target_spacing=target_spacing_np,
            window=window,
            label_path=case["label"],
            output_label_path=output_root / "labels" / f"{case_id}.npz",
        )
        metadata["labeled"][case_id] = case_meta

    for case in tqdm(unlabeled_cases, desc="Preprocess unlabeled"):
        case_id = str(case["case_id"])
        case_meta = preprocess_case(
            image_path=case["image"],
            output_image_path=output_root / "images" / f"{case_id}.npz",
            target_spacing=target_spacing_np,
            window=window,
        )
        metadata["unlabeled"][case_id] = case_meta

    split = create_split(sorted(metadata["labeled"].keys()))
    split["unlabeled"] = sorted(metadata["unlabeled"].keys())

    with open(output_root / "metadata" / "dataset.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)
    with open(output_root / "splits" / "renal_split.json", "w", encoding="utf-8") as f:
        json.dump(split, f, indent=2, ensure_ascii=False)

    return {"metadata": metadata, "split": split}
