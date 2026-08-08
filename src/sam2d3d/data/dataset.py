import json
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

try:
    from scipy.ndimage import gaussian_filter, map_coordinates, rotate
except ImportError:  # pragma: no cover - exercised only when augmentation is enabled
    gaussian_filter = map_coordinates = rotate = None


def _pad_to_shape_3d(array: np.ndarray, target_shape: Tuple[int, int, int]) -> np.ndarray:
    h, w, d = array.shape
    th, tw, td = target_shape

    if h < th or w < tw or d < td:
        pad_h = max(0, th - h)
        pad_w = max(0, tw - w)
        pad_d = max(0, td - d)
        array = np.pad(
            array,
            (
                (pad_h // 2, pad_h - pad_h // 2),
                (pad_w // 2, pad_w - pad_w // 2),
                (pad_d // 2, pad_d - pad_d // 2),
            ),
            mode="constant",
        )
    return array


def _sample_crop_start(
    shape: Tuple[int, int, int],
    target_shape: Tuple[int, int, int],
    random_crop: bool,
) -> Tuple[int, int, int]:
    h, w, d = shape
    th, tw, td = target_shape

    if random_crop:
        start_h = 0 if h == th else random.randint(0, h - th)
        start_w = 0 if w == tw else random.randint(0, w - tw)
        start_d = 0 if d == td else random.randint(0, d - td)
    else:
        start_h = 0 if h == th else (h - th) // 2
        start_w = 0 if w == tw else (w - tw) // 2
        start_d = 0 if d == td else (d - td) // 2
    return start_h, start_w, start_d


def _sample_foreground_crop_start(
    label: np.ndarray,
    image_shape: Tuple[int, int, int],
    target_shape: Tuple[int, int, int],
    min_foreground_fraction: float = 0.001,
    max_attempts: int = 16,
) -> Tuple[int, int, int]:
    foreground_coords = np.argwhere(label > 0)
    if len(foreground_coords) == 0:
        return _sample_crop_start(image_shape, target_shape, random_crop=True)

    h, w, d = image_shape
    th, tw, td = target_shape
    best_start = (0, 0, 0)
    best_fraction = -1.0

    for _ in range(max_attempts):
        center_h, center_w, center_d = foreground_coords[random.randrange(len(foreground_coords))]

        start_h = int(center_h - th // 2)
        start_w = int(center_w - tw // 2)
        start_d = int(center_d - td // 2)

        start_h = min(max(start_h, 0), max(h - th, 0))
        start_w = min(max(start_w, 0), max(w - tw, 0))
        start_d = min(max(start_d, 0), max(d - td, 0))
        start = (start_h, start_w, start_d)
        crop = _crop_3d(label, start, target_shape)
        fraction = float((crop > 0).mean())
        if fraction > best_fraction:
            best_start = start
            best_fraction = fraction
        if fraction >= min_foreground_fraction:
            return start
    return best_start


def _crop_3d(array: np.ndarray, start: Tuple[int, int, int], target_shape: Tuple[int, int, int]) -> np.ndarray:
    start_h, start_w, start_d = start
    th, tw, td = target_shape
    return array[start_h : start_h + th, start_w : start_w + tw, start_d : start_d + td]


def _maybe_flip(image: np.ndarray, label: Optional[np.ndarray], axes: Tuple[int, ...], p: float) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    for axis in axes:
        if random.random() < p:
            image = np.flip(image, axis=axis).copy()
            if label is not None:
                label = np.flip(label, axis=axis).copy()
    return image, label


def _maybe_flip_many(arrays: List[Optional[np.ndarray]], axes: Tuple[int, ...], p: float) -> List[Optional[np.ndarray]]:
    outputs = arrays
    for axis in axes:
        if random.random() < p:
            outputs = [np.flip(array, axis=axis).copy() if array is not None else None for array in outputs]
    return outputs


def _augment_intensity(
    image: np.ndarray,
    scale_range: Tuple[float, float],
    shift_range: Tuple[float, float],
    noise_std: float,
    gamma_range: Tuple[float, float],
    gamma_prob: float,
    gamma_invert_prob: float,
    brightness_mult_range: Tuple[float, float],
    brightness_mult_prob: float,
    contrast_range: Tuple[float, float],
    contrast_prob: float,
) -> np.ndarray:
    scale = random.uniform(*scale_range)
    shift = random.uniform(*shift_range)
    image = image * scale + shift
    if random.random() < brightness_mult_prob:
        image = image * random.uniform(*brightness_mult_range)
    if random.random() < contrast_prob:
        mean = float(image.mean())
        image = (image - mean) * random.uniform(*contrast_range) + mean
    if random.random() < gamma_prob:
        low = float(image.min())
        high = float(image.max())
        normalized = (image - low) / max(high - low, 1e-6)
        invert_gamma = random.random() < gamma_invert_prob
        if invert_gamma:
            normalized = 1.0 - normalized
        gamma = random.uniform(*gamma_range)
        normalized = np.power(np.clip(normalized, 0.0, 1.0), gamma)
        if invert_gamma:
            normalized = 1.0 - normalized
        image = normalized * (high - low) + low
    if noise_std > 0:
        image = image + np.random.normal(0.0, noise_std, size=image.shape).astype(np.float32)
    return image.astype(np.float32)


def _maybe_rotate90(
    image: np.ndarray,
    label: Optional[np.ndarray],
    p: float,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    if random.random() >= p:
        return image, label
    k = random.randint(1, 3)
    image = np.rot90(image, k=k, axes=(0, 1)).copy()
    if label is not None:
        label = np.rot90(label, k=k, axes=(0, 1)).copy()
    return image, label


def _maybe_rotate90_many(arrays: List[Optional[np.ndarray]], p: float) -> List[Optional[np.ndarray]]:
    if random.random() >= p:
        return arrays
    k = random.randint(1, 3)
    return [np.rot90(array, k=k, axes=(0, 1)).copy() if array is not None else None for array in arrays]


def _require_scipy_augmentation() -> None:
    if rotate is None or gaussian_filter is None or map_coordinates is None:
        raise ImportError("scipy is required for arbitrary rotation and elastic deformation augmentations")


def _maybe_rotate_degrees_many(arrays: List[Optional[np.ndarray]], p: float, max_degrees: float) -> List[Optional[np.ndarray]]:
    if p <= 0.0 or random.random() >= p:
        return arrays
    _require_scipy_augmentation()
    outputs = arrays
    for angle, axes in zip([random.uniform(-max_degrees, max_degrees) for _ in range(3)], ((0, 1), (0, 2), (1, 2))):
        outputs = [
            rotate(array, angle=angle, axes=axes, reshape=False, order=3 if idx == 0 else 0, mode="constant", cval=0.0).astype(np.float32)
            if array is not None else None
            for idx, array in enumerate(outputs)
        ]
    return outputs


def _maybe_elastic_deform_many(arrays: List[Optional[np.ndarray]], p: float, alpha: float, sigma: float) -> List[Optional[np.ndarray]]:
    if p <= 0.0 or random.random() >= p:
        return arrays
    _require_scipy_augmentation()
    reference = next((array for array in arrays if array is not None), None)
    if reference is None:
        return arrays
    rng = np.random.default_rng(np.random.randint(0, 2**31 - 1))
    displacement = [gaussian_filter(rng.uniform(-1.0, 1.0, reference.shape), sigma=sigma, mode="reflect") * alpha for _ in range(3)]
    grid = np.meshgrid(*[np.arange(size, dtype=np.float32) for size in reference.shape], indexing="ij")
    coordinates = [grid[axis] + displacement[axis] for axis in range(3)]
    return [
        map_coordinates(array, coordinates, order=3 if idx == 0 else 0, mode="constant", cval=0.0).astype(np.float32)
        if array is not None else None
        for idx, array in enumerate(arrays)
    ]


def _resize_hwd(array: np.ndarray, target_shape: Tuple[int, int, int], mode: str) -> np.ndarray:
    tensor = torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0).unsqueeze(0).float()
    kwargs = {"size": target_shape[::-1], "mode": mode}
    if mode != "nearest":
        kwargs["align_corners"] = False
    resized = F.interpolate(tensor, **kwargs)
    return resized.squeeze(0).squeeze(0).permute(1, 2, 0).numpy().astype(np.float32)


def _center_crop_or_pad_3d(array: np.ndarray, target_shape: Tuple[int, int, int]) -> np.ndarray:
    output = array
    slices = []
    pad_width = []
    for size, target in zip(output.shape, target_shape):
        if size > target:
            start = (size - target) // 2
            slices.append(slice(start, start + target))
            pad_width.append((0, 0))
        else:
            slices.append(slice(0, size))
            pad = target - size
            pad_width.append((pad // 2, pad - pad // 2))
    output = output[tuple(slices)]
    if any(before > 0 or after > 0 for before, after in pad_width):
        output = np.pad(output, pad_width, mode="constant")
    return output.astype(np.float32)


def _maybe_scale_many(
    arrays: List[Optional[np.ndarray]],
    p: float,
    scale_range: Tuple[float, float],
) -> List[Optional[np.ndarray]]:
    if random.random() >= p:
        return arrays
    reference = next((array for array in arrays if array is not None), None)
    if reference is None:
        return arrays
    scale = random.uniform(*scale_range)
    original_shape = reference.shape
    scaled_shape = tuple(max(1, int(round(dim * scale))) for dim in original_shape)
    outputs: List[Optional[np.ndarray]] = []
    for idx, array in enumerate(arrays):
        if array is None:
            outputs.append(None)
            continue
        mode = "trilinear" if idx == 0 else "nearest"
        resized = _resize_hwd(array, scaled_shape, mode=mode)
        outputs.append(_center_crop_or_pad_3d(resized, original_shape))
    return outputs


def _maybe_simulate_low_resolution(
    image: np.ndarray,
    p: float,
    zoom_range: Tuple[float, float],
) -> np.ndarray:
    if random.random() >= p:
        return image
    zoom = random.uniform(*zoom_range)
    low_shape = tuple(max(1, int(round(dim * zoom))) for dim in image.shape)
    low = _resize_hwd(image, low_shape, mode="trilinear")
    return _resize_hwd(low, image.shape, mode="trilinear")


def _gaussian_kernel1d(sigma: float, device: torch.device) -> torch.Tensor:
    radius = max(1, int(round(3.0 * sigma)))
    coords = torch.arange(-radius, radius + 1, device=device, dtype=torch.float32)
    kernel = torch.exp(-(coords * coords) / (2.0 * sigma * sigma))
    return kernel / kernel.sum()


def _maybe_gaussian_blur(
    image: np.ndarray,
    p: float,
    sigma_range: Tuple[float, float],
) -> np.ndarray:
    if random.random() >= p:
        return image
    sigma = random.uniform(*sigma_range)
    tensor = torch.from_numpy(image).permute(2, 0, 1).unsqueeze(0).unsqueeze(0).float()
    device = tensor.device
    kernel = _gaussian_kernel1d(sigma, device=device)
    pad = kernel.numel() // 2

    kd = kernel.view(1, 1, -1, 1, 1)
    kh = kernel.view(1, 1, 1, -1, 1)
    kw = kernel.view(1, 1, 1, 1, -1)
    tensor = F.conv3d(F.pad(tensor, (0, 0, 0, 0, pad, pad), mode="replicate"), kd)
    tensor = F.conv3d(F.pad(tensor, (0, 0, pad, pad, 0, 0), mode="replicate"), kh)
    tensor = F.conv3d(F.pad(tensor, (pad, pad, 0, 0, 0, 0), mode="replicate"), kw)
    return tensor.squeeze(0).squeeze(0).permute(1, 2, 0).numpy().astype(np.float32)


class RenalVolumeDataset(Dataset):
    def __init__(
        self,
        processed_root: str | Path,
        split_json: str | Path,
        split: str,
        patch_size: Tuple[int, int, int],
        labeled: bool,
        augment: bool = False,
        random_crop: Optional[bool] = None,
        flip_prob: float = 0.5,
        intensity_scale_range: Tuple[float, float] = (0.9, 1.1),
        intensity_shift_range: Tuple[float, float] = (-0.1, 0.1),
        noise_std: float = 0.03,
        foreground_sample_prob: float = 0.7,
        min_foreground_fraction: float = 0.001,
        foreground_sample_attempts: int = 16,
        gamma_range: Tuple[float, float] = (0.7, 1.5),
        gamma_prob: float = 0.3,
        gamma_invert_prob: float = 0.1,
        brightness_mult_range: Tuple[float, float] = (0.75, 1.25),
        brightness_mult_prob: float = 0.15,
        contrast_range: Tuple[float, float] = (0.75, 1.25),
        contrast_prob: float = 0.15,
        gaussian_blur_prob: float = 0.2,
        gaussian_blur_sigma_range: Tuple[float, float] = (0.5, 1.0),
        rotate90_prob: float = 0.2,
        rotation_prob: float = 0.0,
        rotation_degrees: float = 15.0,
        elastic_prob: float = 0.0,
        elastic_alpha: float = 8.0,
        elastic_sigma: float = 4.0,
        spatial_scale_prob: float = 0.0,
        spatial_scale_range: Tuple[float, float] = (0.85, 1.25),
        lowres_prob: float = 0.0,
        lowres_zoom_range: Tuple[float, float] = (0.5, 1.0),
        samples_per_epoch: Optional[int] = None,
    ) -> None:
        self.processed_root = Path(processed_root)
        self.patch_size = patch_size
        self.labeled = labeled
        self.augment = augment
        self.random_crop = augment if random_crop is None else random_crop
        self.flip_prob = flip_prob
        self.intensity_scale_range = intensity_scale_range
        self.intensity_shift_range = intensity_shift_range
        self.noise_std = noise_std
        self.foreground_sample_prob = foreground_sample_prob
        self.min_foreground_fraction = min_foreground_fraction
        self.foreground_sample_attempts = foreground_sample_attempts
        self.gamma_range = gamma_range
        self.gamma_prob = gamma_prob
        self.gamma_invert_prob = gamma_invert_prob
        self.brightness_mult_range = brightness_mult_range
        self.brightness_mult_prob = brightness_mult_prob
        self.contrast_range = contrast_range
        self.contrast_prob = contrast_prob
        self.gaussian_blur_prob = gaussian_blur_prob
        self.gaussian_blur_sigma_range = gaussian_blur_sigma_range
        self.rotate90_prob = rotate90_prob
        self.rotation_prob = rotation_prob
        self.rotation_degrees = rotation_degrees
        self.elastic_prob = elastic_prob
        self.elastic_alpha = elastic_alpha
        self.elastic_sigma = elastic_sigma
        self.spatial_scale_prob = spatial_scale_prob
        self.spatial_scale_range = spatial_scale_range
        self.lowres_prob = lowres_prob
        self.lowres_zoom_range = lowres_zoom_range
        self.samples_per_epoch = samples_per_epoch
        with open(split_json, "r", encoding="utf-8") as f:
            split_info = json.load(f)
        self.case_ids: List[str] = split_info[split]

    def __len__(self) -> int:
        return int(self.samples_per_epoch) if self.samples_per_epoch is not None else len(self.case_ids)

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor | str]:
        if self.samples_per_epoch is not None:
            case_id = random.choice(self.case_ids)
        else:
            case_id = self.case_ids[index]
        image = np.load(self.processed_root / "images" / f"{case_id}.npz")["image"].astype(np.float32)
        label: Optional[np.ndarray] = None
        if self.labeled:
            label = np.load(self.processed_root / "labels" / f"{case_id}.npz")["label"].astype(np.float32)

        target_shape = self.patch_size[::-1]
        image = _pad_to_shape_3d(image, target_shape).astype(np.float32)
        if label is not None:
            label = _pad_to_shape_3d(label, target_shape).astype(np.float32)

        if self.random_crop and label is not None and random.random() < self.foreground_sample_prob:
            crop_start = _sample_foreground_crop_start(
                label,
                image.shape,
                target_shape,
                min_foreground_fraction=self.min_foreground_fraction,
                max_attempts=self.foreground_sample_attempts,
            )
        else:
            crop_start = _sample_crop_start(image.shape, target_shape, random_crop=self.random_crop)
        image = _crop_3d(image, crop_start, target_shape).astype(np.float32)
        if label is not None:
            label = _crop_3d(label, crop_start, target_shape).astype(np.float32)

        if self.augment:
            image, label = _maybe_flip(image, label, axes=(0, 1, 2), p=self.flip_prob)
            image, label = _maybe_rotate90(image, label, p=self.rotate90_prob)
            image, label = _maybe_rotate_degrees_many([image, label], p=self.rotation_prob, max_degrees=self.rotation_degrees)
            image, label = _maybe_elastic_deform_many([image, label], p=self.elastic_prob, alpha=self.elastic_alpha, sigma=self.elastic_sigma)
            image, label = _maybe_scale_many([image, label], p=self.spatial_scale_prob, scale_range=self.spatial_scale_range)
            image = _maybe_simulate_low_resolution(image, p=self.lowres_prob, zoom_range=self.lowres_zoom_range)
            image = _maybe_gaussian_blur(image, p=self.gaussian_blur_prob, sigma_range=self.gaussian_blur_sigma_range)
            image = _augment_intensity(
                image,
                scale_range=self.intensity_scale_range,
                shift_range=self.intensity_shift_range,
                noise_std=self.noise_std,
                gamma_range=self.gamma_range,
                gamma_prob=self.gamma_prob,
                gamma_invert_prob=self.gamma_invert_prob,
                brightness_mult_range=self.brightness_mult_range,
                brightness_mult_prob=self.brightness_mult_prob,
                contrast_range=self.contrast_range,
                contrast_prob=self.contrast_prob,
            )

        image_tensor = torch.from_numpy(image).permute(2, 0, 1).unsqueeze(0)

        sample: Dict[str, torch.Tensor | str] = {"case_id": case_id, "image": image_tensor}
        if label is not None:
            label_tensor = torch.from_numpy(label).permute(2, 0, 1).unsqueeze(0)
            sample["label"] = label_tensor
        return sample


class NnUNetNPZDataset(Dataset):
    def __init__(
        self,
        data_root: str | Path,
        split_json: str | Path,
        split: str,
        patch_size: Tuple[int, int, int],
        labeled: bool = True,
        augment: bool = False,
        random_crop: Optional[bool] = None,
        flip_prob: float = 0.5,
        intensity_scale_range: Tuple[float, float] = (0.9, 1.1),
        intensity_shift_range: Tuple[float, float] = (-0.1, 0.1),
        noise_std: float = 0.03,
        foreground_sample_prob: float = 0.7,
        min_foreground_fraction: float = 0.001,
        foreground_sample_attempts: int = 16,
        gamma_range: Tuple[float, float] = (0.7, 1.5),
        gamma_prob: float = 0.3,
        gamma_invert_prob: float = 0.1,
        brightness_mult_range: Tuple[float, float] = (0.75, 1.25),
        brightness_mult_prob: float = 0.15,
        contrast_range: Tuple[float, float] = (0.75, 1.25),
        contrast_prob: float = 0.15,
        gaussian_blur_prob: float = 0.2,
        gaussian_blur_sigma_range: Tuple[float, float] = (0.5, 1.0),
        rotate90_prob: float = 0.0,
        rotation_prob: float = 0.0,
        rotation_degrees: float = 15.0,
        elastic_prob: float = 0.0,
        elastic_alpha: float = 8.0,
        elastic_sigma: float = 4.0,
        spatial_scale_prob: float = 0.0,
        spatial_scale_range: Tuple[float, float] = (0.85, 1.25),
        lowres_prob: float = 0.0,
        lowres_zoom_range: Tuple[float, float] = (0.5, 1.0),
        samples_per_epoch: Optional[int] = None,
    ) -> None:
        self.data_root = Path(data_root)
        self.patch_size = patch_size
        self.labeled = labeled
        self.augment = augment
        self.random_crop = augment if random_crop is None else random_crop
        self.flip_prob = flip_prob
        self.intensity_scale_range = intensity_scale_range
        self.intensity_shift_range = intensity_shift_range
        self.noise_std = noise_std
        self.foreground_sample_prob = foreground_sample_prob
        self.min_foreground_fraction = min_foreground_fraction
        self.foreground_sample_attempts = foreground_sample_attempts
        self.gamma_range = gamma_range
        self.gamma_prob = gamma_prob
        self.gamma_invert_prob = gamma_invert_prob
        self.brightness_mult_range = brightness_mult_range
        self.brightness_mult_prob = brightness_mult_prob
        self.contrast_range = contrast_range
        self.contrast_prob = contrast_prob
        self.gaussian_blur_prob = gaussian_blur_prob
        self.gaussian_blur_sigma_range = gaussian_blur_sigma_range
        self.rotate90_prob = rotate90_prob
        self.rotation_prob = rotation_prob
        self.rotation_degrees = rotation_degrees
        self.elastic_prob = elastic_prob
        self.elastic_alpha = elastic_alpha
        self.elastic_sigma = elastic_sigma
        self.spatial_scale_prob = spatial_scale_prob
        self.spatial_scale_range = spatial_scale_range
        self.lowres_prob = lowres_prob
        self.lowres_zoom_range = lowres_zoom_range
        self.samples_per_epoch = samples_per_epoch
        with open(split_json, "r", encoding="utf-8") as f:
            split_info = json.load(f)
        self.case_ids: List[str] = split_info[split]

    def __len__(self) -> int:
        return int(self.samples_per_epoch) if self.samples_per_epoch is not None else len(self.case_ids)

    def _load_case(self, case_id: str) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        data = np.load(self.data_root / f"{case_id}.npz")["data"].astype(np.float32)
        image = data[0]
        label = data[1] if self.labeled and data.shape[0] > 1 else None
        return image, label

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor | str]:
        case_id = random.choice(self.case_ids) if self.samples_per_epoch is not None else self.case_ids[index]
        image_dhw, label_dhw = self._load_case(case_id)

        image = np.transpose(image_dhw, (1, 2, 0)).astype(np.float32)
        label: Optional[np.ndarray] = None
        valid_mask: Optional[np.ndarray] = None
        if label_dhw is not None:
            label_hwd = np.transpose(label_dhw, (1, 2, 0)).astype(np.float32)
            valid_mask = (label_hwd >= 0).astype(np.float32)
            label = (label_hwd > 0).astype(np.float32)

        target_shape = self.patch_size[::-1]
        image = _pad_to_shape_3d(image, target_shape).astype(np.float32)
        if label is not None:
            label = _pad_to_shape_3d(label, target_shape).astype(np.float32)
        if valid_mask is not None:
            valid_mask = _pad_to_shape_3d(valid_mask, target_shape).astype(np.float32)

        if self.random_crop and label is not None and random.random() < self.foreground_sample_prob:
            crop_start = _sample_foreground_crop_start(
                label,
                image.shape,
                target_shape,
                min_foreground_fraction=self.min_foreground_fraction,
                max_attempts=self.foreground_sample_attempts,
            )
        else:
            crop_start = _sample_crop_start(image.shape, target_shape, random_crop=self.random_crop)
        image = _crop_3d(image, crop_start, target_shape).astype(np.float32)
        if label is not None:
            label = _crop_3d(label, crop_start, target_shape).astype(np.float32)
        if valid_mask is not None:
            valid_mask = _crop_3d(valid_mask, crop_start, target_shape).astype(np.float32)

        if self.augment:
            image, label, valid_mask = _maybe_flip_many([image, label, valid_mask], axes=(0, 1, 2), p=self.flip_prob)
            image, label, valid_mask = _maybe_rotate90_many([image, label, valid_mask], p=self.rotate90_prob)
            image, label, valid_mask = _maybe_rotate_degrees_many([image, label, valid_mask], p=self.rotation_prob, max_degrees=self.rotation_degrees)
            image, label, valid_mask = _maybe_elastic_deform_many([image, label, valid_mask], p=self.elastic_prob, alpha=self.elastic_alpha, sigma=self.elastic_sigma)
            image, label, valid_mask = _maybe_scale_many(
                [image, label, valid_mask],
                p=self.spatial_scale_prob,
                scale_range=self.spatial_scale_range,
            )
            image = _maybe_simulate_low_resolution(image, p=self.lowres_prob, zoom_range=self.lowres_zoom_range)
            image = _maybe_gaussian_blur(image, p=self.gaussian_blur_prob, sigma_range=self.gaussian_blur_sigma_range)
            image = _augment_intensity(
                image,
                scale_range=self.intensity_scale_range,
                shift_range=self.intensity_shift_range,
                noise_std=self.noise_std,
                gamma_range=self.gamma_range,
                gamma_prob=self.gamma_prob,
                gamma_invert_prob=self.gamma_invert_prob,
                brightness_mult_range=self.brightness_mult_range,
                brightness_mult_prob=self.brightness_mult_prob,
                contrast_range=self.contrast_range,
                contrast_prob=self.contrast_prob,
            )

        image_tensor = torch.from_numpy(image).permute(2, 0, 1).unsqueeze(0)
        sample: Dict[str, torch.Tensor | str] = {"case_id": case_id, "image": image_tensor}
        if label is not None:
            sample["label"] = torch.from_numpy(label).permute(2, 0, 1).unsqueeze(0)
        if valid_mask is not None:
            sample["valid_mask"] = torch.from_numpy(valid_mask).permute(2, 0, 1).unsqueeze(0)
        return sample
