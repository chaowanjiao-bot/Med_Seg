import argparse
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

import torch
import numpy as np
from torch.utils.data import DataLoader
from tqdm import tqdm

from sam2d3d.data.dataset import NnUNetNPZDataset, RenalVolumeDataset
from sam2d3d.losses import (
    inter_slice_consistency_loss,
    projection_scl_loss,
    segmentation_loss,
    unlabeled_consistency_loss,
)
from sam2d3d.models.factory import build_model_from_config
from sam2d3d.utils.config import get_gpu_ids, load_json
from sam2d3d.utils.seed import set_seed
from infer import load_case_ids, sliding_window_predict_proba


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train SAM2D-3D prior fusion network.")
    parser.add_argument("--config", type=str, required=True, help="Path to config json.")
    parser.add_argument("--fold", type=int, default=None, help="Optional cross-validation fold index.")
    parser.add_argument("--two-view-scl", action="store_true", help="Use clean and noisy projections for SCL")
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


def compute_foreground_decile_edges(config: dict) -> list[float] | None:
    """Compute fold-specific foreground-fraction deciles from training masks."""
    if float(config.get("lambda_scl", 0.0)) <= 0.0:
        return None
    if str(config.get("scl_positive_mode", "binary")).lower() != "foreground_decile":
        return None

    case_ids = load_case_ids(Path(config["split_json"]), "train")
    fractions: list[float] = []
    for case_id in case_ids:
        if config.get("dataset_format", "processed") == "nnunet_npz":
            data = np.load(Path(config["nnunet_data_root"]) / f"{case_id}.npz")["data"]
            if data.shape[0] < 2:
                raise ValueError(f"Missing label channel for training case: {case_id}")
            raw_label = data[1]
        else:
            raw_label = np.load(Path(config["processed_root"]) / "labels" / f"{case_id}.npz")["label"]
        valid = raw_label >= 0
        denominator = int(valid.sum())
        if denominator == 0:
            continue
        fractions.append(float(((raw_label > 0) & valid).sum() / denominator))

    if len(fractions) < 2:
        raise ValueError("At least two labelled training cases are required for foreground decile bins.")
    edges = np.quantile(np.asarray(fractions, dtype=np.float64), np.arange(0.1, 1.0, 0.1))
    return np.unique(edges).astype(np.float32).tolist()


def build_loader(config: dict, split: str, labeled: bool, shuffle: bool) -> DataLoader:
    augment = split in {"train", "unlabeled"}
    if split == "train" or split == "unlabeled":
        patch_size = tuple(config.get("train_patch_size", config["patch_size"]))
    elif split == "val":
        patch_size = tuple(config.get("val_patch_size", config.get("train_patch_size", config["patch_size"])))
    else:
        patch_size = tuple(config.get("test_patch_size", config.get("val_patch_size", config.get("train_patch_size", config["patch_size"]))))
    nnunet_mode = bool(config.get("nnunet_mode", config.get("dataset_format") == "nnunet_npz"))
    foreground_sample_prob = config.get("foreground_sample_prob", 0.7)
    if nnunet_mode:
        foreground_sample_prob = config.get("oversample_foreground_percent", foreground_sample_prob)
    if split == "val":
        foreground_sample_prob = 0.0

    samples_key = {
        "train": "train_samples_per_epoch",
        "val": "val_samples_per_epoch",
        "unlabeled": "unlabeled_samples_per_epoch",
    }.get(split)
    samples_per_epoch = config.get(samples_key) if samples_key is not None else None
    if split == "train" and "num_iterations_per_epoch" in config:
        samples_per_epoch = int(config["num_iterations_per_epoch"]) * int(config["batch_size"])
    if split == "val" and "num_val_iterations_per_epoch" in config:
        samples_per_epoch = int(config["num_val_iterations_per_epoch"]) * int(config["batch_size"])
    if split == "unlabeled" and "num_unlabeled_iterations_per_epoch" in config:
        samples_per_epoch = int(config["num_unlabeled_iterations_per_epoch"]) * int(config["batch_size"])

    common_kwargs = dict(
        split_json=config["split_json"],
        split=split,
        patch_size=patch_size,
        labeled=labeled,
        augment=augment,
        random_crop=augment or (split == "val" and bool(config.get("nnunet_patch_val", True))),
        flip_prob=config.get("flip_prob", 0.5),
        intensity_scale_range=tuple(config.get("intensity_scale_range", [0.9, 1.1])),
        intensity_shift_range=tuple(config.get("intensity_shift_range", [-0.1, 0.1])),
        noise_std=config.get("augmentation_noise_std", 0.03),
        foreground_sample_prob=foreground_sample_prob,
        min_foreground_fraction=config.get("min_foreground_fraction", 0.001),
        foreground_sample_attempts=config.get("foreground_sample_attempts", 16),
        gamma_range=tuple(config.get("gamma_range", [0.7, 1.5])),
        gamma_prob=config.get("gamma_prob", 0.3),
        gamma_invert_prob=config.get("gamma_invert_prob", 0.1),
        brightness_mult_range=tuple(config.get("brightness_mult_range", [0.75, 1.25])),
        brightness_mult_prob=config.get("brightness_mult_prob", 0.15),
        contrast_range=tuple(config.get("contrast_range", [0.75, 1.25])),
        contrast_prob=config.get("contrast_prob", 0.15),
        gaussian_blur_prob=config.get("gaussian_blur_prob", 0.2),
        gaussian_blur_sigma_range=tuple(config.get("gaussian_blur_sigma_range", [0.5, 1.0])),
        rotate90_prob=config.get("rotate90_prob", 0.2),
        rotation_prob=config.get("rotation_prob", 0.0),
        rotation_degrees=config.get("rotation_degrees", 15.0),
        elastic_prob=config.get("elastic_prob", 0.0),
        elastic_alpha=config.get("elastic_alpha", 8.0),
        elastic_sigma=config.get("elastic_sigma", 4.0),
        spatial_scale_prob=config.get("spatial_scale_prob", 0.0),
        spatial_scale_range=tuple(config.get("spatial_scale_range", [0.85, 1.25])),
        lowres_prob=config.get("lowres_prob", 0.0),
        lowres_zoom_range=tuple(config.get("lowres_zoom_range", [0.5, 1.0])),
        samples_per_epoch=samples_per_epoch,
    )
    if config.get("dataset_format", "processed") == "nnunet_npz":
        dataset = NnUNetNPZDataset(data_root=config["nnunet_data_root"], **common_kwargs)
    else:
        dataset = RenalVolumeDataset(processed_root=config["processed_root"], **common_kwargs)
    return DataLoader(
        dataset,
        batch_size=config["batch_size"],
        shuffle=shuffle,
        num_workers=config["num_workers"],
        pin_memory=torch.cuda.is_available(),
        persistent_workers=config["num_workers"] > 0,
    )


def build_optimizer(model: torch.nn.Module, config: dict) -> torch.optim.Optimizer:
    base_lr = config["lr"]
    weight_decay = config["weight_decay"]
    mobile_sam_lr = config.get("mobile_sam_lr", base_lr * 0.1)
    optimizer_name = str(config.get("optimizer", "adamw")).lower()

    module = model.module if isinstance(model, torch.nn.DataParallel) else model
    mobile_sam_params = []
    project_params = []
    other_params = []

    for name, param in module.named_parameters():
        if not param.requires_grad:
            continue
        if name.startswith("slice_encoder.sam."):
            mobile_sam_params.append(param)
        elif name.startswith("slice_encoder.project."):
            project_params.append(param)
        else:
            other_params.append(param)

    param_groups = []
    if other_params:
        param_groups.append({"params": other_params, "lr": base_lr, "weight_decay": weight_decay})
    if project_params:
        param_groups.append({"params": project_params, "lr": base_lr, "weight_decay": weight_decay})
    if mobile_sam_params:
        param_groups.append({"params": mobile_sam_params, "lr": mobile_sam_lr, "weight_decay": weight_decay})

    if optimizer_name == "adamw":
        return torch.optim.AdamW(param_groups, betas=tuple(config.get("adamw_betas", [0.9, 0.999])))
    if optimizer_name == "sgd":
        return torch.optim.SGD(
            param_groups,
            momentum=float(config.get("momentum", 0.99)),
            nesterov=bool(config.get("nesterov", True)),
        )
    raise ValueError(f"Unsupported optimizer: {optimizer_name}")


def supervised_segmentation_loss(
    outputs: dict,
    label: torch.Tensor,
    config: dict,
    valid_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    loss_kwargs = {
        "mode": config.get("seg_loss_mode", "bce_dice"),
        "focal_gamma": config.get("focal_gamma", 2.0),
        "focal_alpha": config.get("focal_alpha", 0.25),
        "tversky_alpha": config.get("tversky_alpha", 0.3),
        "tversky_beta": config.get("tversky_beta", 0.7),
    }
    aux_logits = outputs.get("aux_logits", [])
    if config.get("nnunet_deep_supervision", config.get("nnunet_mode", False)) and aux_logits:
        configured = config.get("deep_supervision_weights")
        if configured is not None:
            weights = np.asarray([1.0, *configured], dtype=np.float32)
            if len(weights) != len(aux_logits) + 1:
                raise ValueError("deep_supervision_weights must contain one value per auxiliary head")
            weights = weights / weights.sum()
        else:
            weights = np.array([1.0 / (2 ** i) for i in range(len(aux_logits) + 1)], dtype=np.float32)
            weights[-1] = 0.0
            weights = weights / weights.sum()
        loss = float(weights[0]) * segmentation_loss(outputs["logits"], label, valid_mask=valid_mask, **loss_kwargs)
        for aux_logit, weight in zip(aux_logits, weights[1:]):
            loss = loss + float(weight) * segmentation_loss(aux_logit, label, valid_mask=valid_mask, **loss_kwargs)
        return loss

    loss = segmentation_loss(outputs["logits"], label, valid_mask=valid_mask, **loss_kwargs)
    aux_logits = outputs.get("aux_logits", [])
    aux_weights = config.get("deep_supervision_weights", [0.5, 0.25])
    for aux_logit, weight in zip(aux_logits, aux_weights):
        loss = loss + float(weight) * segmentation_loss(aux_logit, label, valid_mask=valid_mask, **loss_kwargs)
    return loss


def build_scheduler(optimizer: torch.optim.Optimizer, config: dict):
    scheduler_name = str(config.get("scheduler", "cosine")).lower()
    if scheduler_name == "none":
        return None
    if scheduler_name == "poly":
        epochs = int(config["epochs"])
        power = float(config.get("poly_power", 0.9))
        warmup_epochs = int(config.get("warmup_epochs", 0))

        def lr_lambda(epoch: int) -> float:
            if warmup_epochs > 0 and epoch < warmup_epochs:
                return float(epoch + 1) / float(warmup_epochs)
            adjusted_epoch = max(epoch - warmup_epochs, 0)
            adjusted_total = max(epochs - warmup_epochs, 1)
            return max((1.0 - adjusted_epoch / adjusted_total) ** power, 0.0)

        return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
    if scheduler_name == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=int(config["epochs"]),
            eta_min=float(config.get("min_lr", 1e-6)),
        )
    raise ValueError(f"Unsupported scheduler: {scheduler_name}")


@torch.no_grad()
def evaluate(model: torch.nn.Module, loader: DataLoader, device: torch.device, config: dict) -> dict:
    model.eval()
    total_loss = 0.0
    total_dice = 0.0
    count = 0
    for batch in loader:
        image = batch["image"].to(device)
        label = batch["label"].to(device)
        valid_mask = batch.get("valid_mask")
        valid_mask = valid_mask.to(device) if valid_mask is not None else None
        outputs = model(image)
        loss = segmentation_loss(
            outputs["logits"],
            label,
            mode=config.get("seg_loss_mode", "bce_dice"),
            focal_gamma=config.get("focal_gamma", 2.0),
            focal_alpha=config.get("focal_alpha", 0.25),
            tversky_alpha=config.get("tversky_alpha", 0.3),
            tversky_beta=config.get("tversky_beta", 0.7),
            valid_mask=valid_mask,
        )
        pred = (torch.sigmoid(outputs["logits"]) > 0.5).float()
        if valid_mask is not None:
            pred = pred * valid_mask
            label = label * valid_mask
        inter = (pred * label).sum(dim=(1, 2, 3, 4))
        union = pred.sum(dim=(1, 2, 3, 4)) + label.sum(dim=(1, 2, 3, 4))
        dice = ((2 * inter + 1e-6) / (union + 1e-6)).mean()
        total_loss += float(loss.item())
        total_dice += float(dice.item())
        count += 1
    return {"loss": total_loss / max(count, 1), "dice": total_dice / max(count, 1)}


@torch.no_grad()
def evaluate_full_volume(model: torch.nn.Module, config: dict, device: torch.device) -> dict:
    model.eval()
    processed_root = Path(config["processed_root"])
    case_ids = load_case_ids(Path(config["split_json"]), "val")
    patch_size = tuple(config.get("val_patch_size", config.get("test_patch_size", config["patch_size"])))
    overlap = float(config.get("val_overlap", config.get("inference_overlap", 0.5)))
    if "val_thresholds" in config:
        thresholds = [float(value) for value in config["val_thresholds"]]
    else:
        thresholds = [float(config.get("val_threshold", 0.5))]

    total_dice = {threshold: 0.0 for threshold in thresholds}
    count = 0
    for case_id in tqdm(case_ids, desc="Full-volume val", leave=False):
        if config.get("dataset_format", "processed") == "nnunet_npz":
            data = np.load(Path(config["nnunet_data_root"]) / f"{case_id}.npz")["data"].astype(np.float32)
            image_np = np.transpose(data[0], (1, 2, 0))
            raw_label = np.transpose(data[1], (1, 2, 0))
            label_np = (raw_label > 0).astype(np.float32)
            valid_np = (raw_label >= 0).astype(np.float32)
        else:
            image_np = np.load(processed_root / "images" / f"{case_id}.npz")["image"].astype(np.float32)
            label_np = np.load(processed_root / "labels" / f"{case_id}.npz")["label"].astype(np.float32)
            valid_np = np.ones_like(label_np, dtype=np.float32)
        prob_np = sliding_window_predict_proba(
            model=model,
            image_np=image_np,
            patch_size_dhw=patch_size,
            overlap=overlap,
            device=device,
        )
        label = torch.from_numpy(label_np.astype("float32") * valid_np)
        for threshold in thresholds:
            pred = torch.from_numpy((prob_np > threshold).astype("float32") * valid_np)
            inter = (pred * label).sum()
            union = pred.sum() + label.sum()
            dice = (2 * inter + 1e-6) / (union + 1e-6)
            total_dice[threshold] += float(dice.item())
        count += 1
    threshold_dice = {str(threshold): value / max(count, 1) for threshold, value in total_dice.items()}
    best_threshold = max(thresholds, key=lambda threshold: threshold_dice[str(threshold)])
    return {
        "loss": 0.0,
        "dice": threshold_dice[str(best_threshold)],
        "threshold": best_threshold,
        "threshold_dice": threshold_dice,
        "mode": "full_volume",
    }


def validate_required_mobile_sam(model: torch.nn.Module, config: dict) -> None:
    if not bool(config.get("require_mobile_sam_checkpoint", False)):
        return
    checkpoint = Path(config.get("mobile_sam_checkpoint", ""))
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Required MobileSAM checkpoint not found: {checkpoint}")
    slice_encoder = getattr(model, "slice_encoder", None)
    if slice_encoder is None or getattr(slice_encoder, "sam", None) is None:
        raise RuntimeError(
            "The required MobileSAM checkpoint could not be loaded; refusing to use the fallback encoder."
        )


def main() -> None:
    args = parse_args()
    config = load_json(args.config, resolve_base=ROOT)
    if args.two_view_scl:
        config["two_view_scl"] = True
        config["run_dir"] = str(Path(config["run_dir"]) / "two_view_scl")
    two_view = bool(config.get("two_view_scl", False)) and config["lambda_scl"] > 0
    if two_view and float(config.get("perturbation_noise_std", 0.1)) <= 0:
        raise ValueError("Two-view SCL requires positive perturbation_noise_std")
    config = apply_fold_config(config, args.fold)
    set_seed(config["seed"])
    decile_edges = compute_foreground_decile_edges(config)
    if decile_edges is not None:
        config["scl_foreground_bin_edges"] = decile_edges

    run_dir = Path(config["run_dir"])
    run_dir.mkdir(parents=True, exist_ok=True)
    with open(run_dir / "resolved_config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, ensure_ascii=False)

    requested_gpu_ids = get_gpu_ids(config)
    if torch.cuda.is_available():
        valid_gpu_ids = [gpu_id for gpu_id in requested_gpu_ids if 0 <= gpu_id < torch.cuda.device_count()]
        if requested_gpu_ids and not valid_gpu_ids:
            raise RuntimeError(
                f"Requested gpu_ids={requested_gpu_ids}, but visible cuda device count is {torch.cuda.device_count()}."
            )
        if valid_gpu_ids:
            device = torch.device(f"cuda:{valid_gpu_ids[0]}")
            print(f"Using GPUs: {valid_gpu_ids}")
        else:
            device = torch.device("cuda:0")
            print("Using GPU: [0]")
    else:
        valid_gpu_ids = []
        device = torch.device("cpu")
        print("Using device: cpu")

    base_model = build_model_from_config(config).to(device)
    validate_required_mobile_sam(base_model, config)
    if len(valid_gpu_ids) > 1:
        model: torch.nn.Module = torch.nn.DataParallel(
            base_model,
            device_ids=valid_gpu_ids,
            output_device=valid_gpu_ids[0],
        )
    else:
        model = base_model

    optimizer = build_optimizer(model, config)
    scheduler = build_scheduler(optimizer, config)
    use_amp = bool(config.get("amp", True)) and device.type == "cuda"
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    train_loader = build_loader(config, "train", labeled=True, shuffle=True)
    val_loader = build_loader(config, "val", labeled=True, shuffle=False)
    use_unlabeled = config.get("lambda_unlabeled", 0.0) > 0.0
    unlabeled_loader = build_loader(config, "unlabeled", labeled=False, shuffle=True) if use_unlabeled else None

    best_dice = -1.0
    for epoch in range(1, config["epochs"] + 1):
        model.train()
        epoch_loss = 0.0
        scl_batches = valid_batches = 0
        scl_total = 0.0
        unlabeled_iter = iter(unlabeled_loader) if unlabeled_loader is not None else None
        progress = tqdm(train_loader, desc=f"Epoch {epoch}/{config['epochs']}")

        for batch in progress:
            image = batch["image"].to(device)
            label = batch["label"].to(device)
            valid_mask = batch.get("valid_mask")
            valid_mask = valid_mask.to(device) if valid_mask is not None else None
            with torch.cuda.amp.autocast(enabled=use_amp):
                outputs = model(image)

                seg = supervised_segmentation_loss(outputs, label, config, valid_mask=valid_mask)
                cons = inter_slice_consistency_loss(outputs["logits"], valid_mask=valid_mask)
                lambda_perturbation = float(config.get("lambda_perturbation", 0.0))
                if two_view or lambda_perturbation > 0.0:
                    noise_std = float(config.get("perturbation_noise_std", 0.1))
                    noisy_outputs = model(image + noise_std * torch.randn_like(image))
                stats = {}
                scl_edges = config.get("scl_foreground_bin_edges")
                scl_edge_tensor = torch.tensor(scl_edges, device=device) if scl_edges is not None else None
                scl = projection_scl_loss(
                    outputs["proj_features"],
                    label,
                    temperature=float(config.get("scl_temperature", 0.1)),
                    valid_mask=valid_mask,
                    foreground_bin_edges=scl_edge_tensor,
                    second_features=noisy_outputs["proj_features"] if two_view else None,
                    batch_stats=stats if two_view else None,
                )
                if two_view:
                    scl_batches += 1
                    valid_batches += int(stats["has_negatives"])
                    scl_total += scl.detach().item()
                loss = seg + config["lambda_consistency"] * cons + config["lambda_scl"] * scl

                if lambda_perturbation > 0.0:
                    perturbation = unlabeled_consistency_loss(outputs["logits"], noisy_outputs["logits"])
                    loss = loss + lambda_perturbation * perturbation

                if use_unlabeled and unlabeled_iter is not None:
                    try:
                        unlabeled_batch = next(unlabeled_iter)
                    except StopIteration:
                        unlabeled_iter = iter(unlabeled_loader)
                        unlabeled_batch = next(unlabeled_iter)

                    unlabeled_image = unlabeled_batch["image"].to(device)
                    noisy_image = unlabeled_image + 0.03 * torch.randn_like(unlabeled_image)
                    unlabeled_a = model(unlabeled_image)
                    unlabeled_b = model(noisy_image)
                    loss = loss + config["lambda_unlabeled"] * unlabeled_consistency_loss(
                        unlabeled_a["logits"], unlabeled_b["logits"]
                    )

            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            grad_clip_norm = float(config.get("grad_clip_norm", 0.0))
            if grad_clip_norm > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
            scaler.step(optimizer)
            scaler.update()

            epoch_loss += float(loss.item())
            progress.set_postfix(loss=f"{loss.item():.4f}")

        if two_view and scl_batches:
            print(f"Epoch {epoch}: mean_scl={scl_total/scl_batches:.6f} "
                  f"batches_with_positives_and_negatives={valid_batches}/{scl_batches}")
        if epoch % config["val_interval"] == 0:
            if config.get("full_volume_val", False):
                metrics = evaluate_full_volume(model, config, device)
            else:
                metrics = evaluate(model, val_loader, device, config)
            print(
                f"Epoch {epoch}: train_loss={epoch_loss / max(len(train_loader), 1):.4f} "
                f"val_loss={metrics['loss']:.4f} val_dice={metrics['dice']:.4f} "
                f"val_mode={metrics.get('mode', 'patch')}"
            )
            model_state = model.module.state_dict() if isinstance(model, torch.nn.DataParallel) else model.state_dict()
            state = {
                "epoch": epoch,
                "model": model_state,
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict() if scheduler is not None else None,
                "scaler": scaler.state_dict() if use_amp else None,
                "metrics": metrics,
                "config": config,
                "gpu_ids": valid_gpu_ids,
            }
            torch.save(state, run_dir / "last.pt")
            if metrics["dice"] > best_dice:
                best_dice = metrics["dice"]
                torch.save(state, run_dir / "best.pt")
        if scheduler is not None:
            scheduler.step()


if __name__ == "__main__":
    main()

