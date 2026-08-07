from __future__ import annotations

import torch.nn as nn

from .network import SAM2D3DPriorFusionNet
from .network_v2 import SAM2D3DPriorFusionNetV2


def build_model_from_config(config: dict) -> nn.Module:
    model_version = str(config.get("model_version", "v1")).lower()
    model_cls = {
        "v1": SAM2D3DPriorFusionNet,
        "sam2d3d": SAM2D3DPriorFusionNet,
        "v2": SAM2D3DPriorFusionNetV2,
        "sam2d3d_v2": SAM2D3DPriorFusionNetV2,
    }.get(model_version)
    if model_cls is None:
        raise ValueError(f"Unsupported model_version: {model_version}")

    return model_cls(
        feature_dim=config["feature_dim"],
        num_classes=config["num_classes"],
        use_mobile_sam=config["use_mobile_sam"],
        mobile_sam_checkpoint=config["mobile_sam_checkpoint"],
        mobile_sam_trainable=config.get("mobile_sam_trainable", False),
        mobile_sam_input_size=config.get("mobile_sam_input_size", 256),
        mobile_sam_finetune_mode=config.get("mobile_sam_finetune_mode", "last_layers"),
        mobile_sam_trainable_layers=config.get("mobile_sam_trainable_layers", 1),
        dropout_p=config.get("dropout_p", 0.0),
        norm_type=config.get("norm_type", "group"),
        norm_groups=config.get("norm_groups", 8),
    )
