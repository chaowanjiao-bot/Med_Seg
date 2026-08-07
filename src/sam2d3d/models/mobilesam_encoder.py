from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .lora import inject_lora, iter_lora_modules


@dataclass
class MobileSAMConfig:
    checkpoint_path: str | None = None
    device: str = "cuda"
    image_resolution: int = 384
    model_size: str = "tiny"


class MobileSAMImageEncoderWrapper(nn.Module):
    def __init__(
        self,
        config: MobileSAMConfig,
        enable_lora: bool = True,
        lora_rank: int = 8,
        lora_alpha: float = 16.0,
        lora_dropout: float = 0.0,
        freeze_non_lora: bool = False,
        train_backbone: bool = True,
        lora_stage_indices: tuple[int, ...] = (2, 3),
    ) -> None:
        super().__init__()
        self.backbone, self.load_info = self._build_backbone(config)
        self.expected_input_size = (config.image_resolution, config.image_resolution)
        self.train_backbone = train_backbone
        self.lora_stage_indices = tuple(sorted(set(lora_stage_indices)))
        self.pruned_modules: list[str] = []
        self.partial_unfreeze_layout: dict[str, Any] = {
            "full_backbone_trainable": train_backbone,
            "neck": train_backbone,
            "last_blocks": [],
            "core_blocks": [],
        }
        self.lora_layout: dict[str, Any] = {
            "enabled": enable_lora,
            "strategy": "late_stages_qkv_proj_mlp" if enable_lora else "disabled",
            "backbone": "mobilesam",
            "rank": lora_rank,
            "alpha": lora_alpha,
            "dropout": lora_dropout,
            "stages": self.lora_stage_indices,
            "partial_unfreeze": self.partial_unfreeze_layout,
        }
        if enable_lora and lora_rank > 0:
            self._inject_stage_lora(
                rank=lora_rank,
                alpha=lora_alpha,
                dropout=lora_dropout,
                target_keywords=("qkv", "proj", "fc1", "fc2"),
            )
            if freeze_non_lora:
                self._freeze_non_lora_parameters()
        if not train_backbone:
            for param in self.backbone.parameters():
                param.requires_grad = False
        self.freeze_summary = self._summarize_trainable_state()

    def _inject_stage_lora(
        self,
        rank: int,
        alpha: float,
        dropout: float,
        target_keywords: tuple[str, ...],
    ) -> None:
        for stage_idx in self.lora_stage_indices:
            if stage_idx < 0 or stage_idx >= len(self.backbone.layers):
                continue
            inject_lora(
                self.backbone.layers[stage_idx],
                rank=rank,
                alpha=alpha,
                dropout=dropout,
                target_keywords=target_keywords,
            )
        inject_lora(
            self.backbone.neck,
            rank=rank,
            alpha=alpha,
            dropout=dropout,
            target_keywords=("0", "2"),
        )

    def _freeze_non_lora_parameters(self) -> None:
        for param in self.backbone.parameters():
            param.requires_grad = False
        for module in iter_lora_modules(self.backbone):
            module.freeze_base()
            module.lora_a.requires_grad = True
            module.lora_b.requires_grad = True

    def _build_backbone(self, config: MobileSAMConfig) -> tuple[nn.Module, dict[str, Any]]:
        try:
            from .mobilesam_tinyvit import TinyViT
        except ImportError as exc:
            raise ImportError(
                "Unable to import the local MobileSAM TinyViT backbone. Make sure sam_fgdlora/models/mobilesam_tinyvit.py and its dependencies are available."
            ) from exc

        if config.model_size != "tiny":
            raise ValueError(f"Unsupported MobileSAM model size: {config.model_size}")

        backbone = TinyViT(
            img_size=config.image_resolution,
            in_chans=3,
            num_classes=1000,
            embed_dims=[64, 128, 160, 320],
            depths=[2, 2, 6, 2],
            num_heads=[2, 4, 5, 10],
            window_sizes=[7, 7, 14, 7],
            mlp_ratio=4.0,
            drop_rate=0.0,
            drop_path_rate=0.0,
            use_checkpoint=False,
            mbconv_expand_ratio=4.0,
            local_conv_size=3,
            layer_lr_decay=0.8,
        )
        checkpoint_path = config.checkpoint_path
        loaded_keys = 0
        missing_keys: list[str] = []
        unexpected_keys: list[str] = []
        if checkpoint_path is not None:
            checkpoint_path = str(Path(checkpoint_path).expanduser().resolve())
            if not Path(checkpoint_path).exists():
                raise FileNotFoundError(f"MobileSAM checkpoint not found: {checkpoint_path}")
            state = torch.load(checkpoint_path, map_location="cpu")
            if isinstance(state, dict):
                for key in ("state_dict", "model"):
                    if key in state and isinstance(state[key], dict):
                        state = state[key]
                        break
            if not isinstance(state, dict):
                raise RuntimeError("Unsupported MobileSAM checkpoint format.")
            cleaned_state, loaded_keys = self._clean_state_dict(state)
            incompatible = backbone.load_state_dict(cleaned_state, strict=False)
            missing_keys = list(incompatible.missing_keys)
            unexpected_keys = list(incompatible.unexpected_keys)
        else:
            raise ValueError(
                "MobileSAM pretrained weights are required. Provide --mobilesam-checkpoint-path."
            )

        load_info: dict[str, Any] = {
            "source": "local",
            "checkpoint_path": checkpoint_path,
            "loaded_keys": loaded_keys,
            "missing_keys": missing_keys,
            "unexpected_keys": unexpected_keys,
        }
        return backbone, load_info

    @staticmethod
    def _clean_state_dict(state_dict: dict[str, torch.Tensor]) -> tuple[dict[str, torch.Tensor], int]:
        prefix_candidates = (
            "image_encoder.",
            "module.image_encoder.",
            "backbone.image_encoder.",
            "module.backbone.image_encoder.",
            "module.",
        )
        best_prefix = ""
        best_count = 0
        for prefix in prefix_candidates:
            count = sum(1 for key in state_dict if key.startswith(prefix))
            if count > best_count:
                best_prefix = prefix
                best_count = count

        cleaned: dict[str, torch.Tensor] = {}
        for key, value in state_dict.items():
            new_key = key
            if best_prefix and key.startswith(best_prefix):
                new_key = key[len(best_prefix) :]
            if new_key.startswith("image_encoder."):
                new_key = new_key[len("image_encoder.") :]
            cleaned[new_key] = value
        return cleaned, len(cleaned)

    @staticmethod
    def _tokens_to_map(tokens: torch.Tensor, hw: tuple[int, int]) -> torch.Tensor:
        b, n, c = tokens.shape
        h, w = hw
        if h * w != n:
            side = int(n**0.5)
            h = w = side
        return tokens.view(b, h, w, c).permute(0, 3, 1, 2).contiguous()

    def _run_backbone(self, x: torch.Tensor) -> list[torch.Tensor]:
        features: list[torch.Tensor] = []
        x = self.backbone.patch_embed(x)
        features.append(x)

        x = self.backbone.layers[0](x)
        if len(self.backbone.layers) > 1:
            features.append(self._tokens_to_map(x, self.backbone.layers[1].input_resolution))

        x = self.backbone.layers[1](x)
        if len(self.backbone.layers) > 2:
            features.append(self._tokens_to_map(x, self.backbone.layers[2].input_resolution))

        x = self.backbone.layers[2](x)
        x = self.backbone.layers[3](x)
        final_map = self._tokens_to_map(x, self.backbone.layers[3].input_resolution)
        neck = self.backbone.neck(final_map)
        features.append(neck)
        return features[:4]

    def _summarize_trainable_state(self) -> dict[str, int | bool]:
        total_params = 0
        trainable_params = 0
        lora_trainable = 0
        for param in self.backbone.parameters():
            count = param.numel()
            total_params += count
            if param.requires_grad:
                trainable_params += count
        for module in iter_lora_modules(self.backbone):
            if module.lora_a.requires_grad:
                lora_trainable += module.lora_a.numel()
            if module.lora_b.requires_grad:
                lora_trainable += module.lora_b.numel()
        return {
            "total": total_params,
            "trainable": trainable_params,
            "frozen": total_params - trainable_params,
            "lora_trainable": lora_trainable,
            "non_lora_trainable": trainable_params - lora_trainable,
            "backbone_effectively_frozen": trainable_params == 0,
        }

    def _set_lora_runtime_scale(self, lora_scale: torch.Tensor | None) -> None:
        for module in iter_lora_modules(self.backbone):
            module.set_runtime_scale(lora_scale)

    def set_backbone_train_mode(self, mode: bool) -> None:
        self.backbone.train(mode)

    def forward(self, x: torch.Tensor, lora_scale: torch.Tensor | None = None) -> list[torch.Tensor]:
        self._set_lora_runtime_scale(lora_scale)
        if x.shape[-2:] != self.expected_input_size:
            x = F.interpolate(x, size=self.expected_input_size, mode="bilinear", align_corners=False)
        if self.train_backbone:
            return self._run_backbone(x)
        with torch.no_grad():
            return self._run_backbone(x)
