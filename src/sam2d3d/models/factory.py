from __future__ import annotations
import torch.nn as nn
from .network import SAM2D3DPriorFusionNet
from .network_v2 import SAM2D3DPriorFusionNetV2


def build_model_from_config(config: dict) -> nn.Module:
    version = str(config.get("model_version", "v1")).lower()
    classes = {"v1": SAM2D3DPriorFusionNet, "sam2d3d": SAM2D3DPriorFusionNet,
               "v2": SAM2D3DPriorFusionNetV2, "sam2d3d_v2": SAM2D3DPriorFusionNetV2}
    if version not in classes: raise ValueError(f"Unsupported model_version: {version}")
    kwargs = dict(feature_dim=config["feature_dim"], num_classes=config["num_classes"],
        use_mobile_sam=config["use_mobile_sam"], mobile_sam_checkpoint=config["mobile_sam_checkpoint"],
        mobile_sam_trainable=config.get("mobile_sam_trainable", False),
        mobile_sam_input_size=config.get("mobile_sam_input_size", 256),
        mobile_sam_finetune_mode=config.get("mobile_sam_finetune_mode", "last_layers"),
        mobile_sam_trainable_layers=config.get("mobile_sam_trainable_layers", 1),
        dropout_p=config.get("dropout_p", 0.0), norm_type=config.get("norm_type", "group"),
        norm_groups=config.get("norm_groups", 8))
    if version in ("v1", "sam2d3d"):
        kwargs.update(transformer_embed_dim=config.get("transformer_embed_dim", 256),
            transformer_heads=config.get("transformer_heads", 8), transformer_layers=config.get("transformer_layers", 4),
            transformer_token_grid_dhw=tuple(config.get("transformer_token_grid_dhw", [4, 8, 8])),
            use_prior=config.get("use_prior", True), use_pfm=config.get("use_pfm", True),
            fusion_strategy=config.get("fusion_strategy", "gated"), use_transformer=config.get("use_transformer", True),
            use_decoder_attention=config.get("use_decoder_attention", True), use_msc=config.get("use_msc", True))
    return classes[version](**kwargs)
