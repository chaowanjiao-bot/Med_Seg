from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class LightweightSlicePriorEncoder(nn.Module):
    def __init__(self, in_channels: int = 1, feature_dim: int = 64) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.InstanceNorm2d(32),
            nn.GELU(),
            nn.Conv2d(32, feature_dim, kernel_size=3, padding=1, stride=2),
            nn.InstanceNorm2d(feature_dim),
            nn.GELU(),
            nn.Conv2d(feature_dim, feature_dim, kernel_size=3, padding=1, stride=2),
            nn.InstanceNorm2d(feature_dim),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)


class MobileSAMAdapter(nn.Module):
    def __init__(
        self,
        feature_dim: int = 64,
        checkpoint: Optional[str] = None,
        trainable: bool = False,
        input_size: int = 256,
        finetune_mode: str = "last_layers",
        trainable_layers: int = 1,
    ) -> None:
        super().__init__()
        self.feature_dim = feature_dim
        self.checkpoint = checkpoint
        self.trainable = trainable
        self.input_size = input_size
        self.finetune_mode = finetune_mode
        self.trainable_layers = trainable_layers
        self._loaded = False
        self.fallback = LightweightSlicePriorEncoder(feature_dim=feature_dim)
        self.sam = None
        self.project = nn.Conv2d(256, self.feature_dim, kernel_size=1)
        self.load_info = None
        self._try_load()

    def _try_load(self) -> None:
        if self._loaded:
            return
        self._loaded = True
        try:
            from .mobilesam_tinyvit import TinyViT

            self.sam = TinyViT(
                img_size=self.input_size,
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
            checkpoint = torch.load(self.checkpoint, map_location="cpu") if self.checkpoint else None
            if checkpoint is None:
                raise ValueError("MobileSAM checkpoint path is required.")
            if isinstance(checkpoint, dict):
                for key in ("state_dict", "model"):
                    if key in checkpoint and isinstance(checkpoint[key], dict):
                        checkpoint = checkpoint[key]
                        break
            if not isinstance(checkpoint, dict):
                raise RuntimeError("Unsupported MobileSAM checkpoint format.")
            cleaned_state = {}
            for key, value in checkpoint.items():
                if key.startswith("image_encoder."):
                    cleaned_state[key[len("image_encoder."):]] = value
                else:
                    cleaned_state[key] = value
            incompatible = self.sam.load_state_dict(cleaned_state, strict=False)
            self.load_info = {
                "missing_keys": list(incompatible.missing_keys),
                "unexpected_keys": list(incompatible.unexpected_keys),
            }
            for param in self.fallback.parameters():
                param.requires_grad = False
            self._configure_sam_trainable()
            if not self.trainable:
                self.sam.eval()
        except Exception:
            self.sam = None
            self.load_info = None

    def _configure_sam_trainable(self) -> None:
        if self.sam is None:
            return
        for param in self.sam.parameters():
            param.requires_grad = False
        if not self.trainable:
            return
        if self.finetune_mode == "full":
            for param in self.sam.parameters():
                param.requires_grad = True
            return
        if self.finetune_mode == "last_layers":
            trainable_layers = max(0, int(self.trainable_layers))
            if trainable_layers > 0 and hasattr(self.sam, "layers"):
                for layer in self.sam.layers[-trainable_layers:]:
                    for param in layer.parameters():
                        param.requires_grad = True
            if hasattr(self.sam, "neck"):
                for param in self.sam.neck.parameters():
                    param.requires_grad = True
            return
        if self.finetune_mode == "neck":
            if hasattr(self.sam, "neck"):
                for param in self.sam.neck.parameters():
                    param.requires_grad = True
            return
        raise ValueError(f"Unsupported MobileSAM finetune mode: {self.finetune_mode}")

    def train(self, mode: bool = True):
        super().train(mode)
        if self.sam is not None and self.trainable and self.finetune_mode != "full":
            self.sam.eval()
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Independently min-max normalise every slice as specified in the manuscript.
        flat = x.flatten(1)
        minimum = flat.min(dim=1).values[:, None, None, None]
        maximum = flat.max(dim=1).values[:, None, None, None]
        x = (x - minimum) / (maximum - minimum).clamp_min(1e-6)

        if getattr(self, "sam", None) is None:
            return self.fallback(x)
        if x.shape[-2:] != (self.input_size, self.input_size):
            resized = F.interpolate(x, size=(self.input_size, self.input_size), mode="bilinear", align_corners=False)
        else:
            resized = x

        image_3c = resized.repeat(1, 3, 1, 1)
        if self.trainable:
            features, _ = self.sam(image_3c)
        else:
            with torch.no_grad():
                features, _ = self.sam(image_3c)
        projected = self.project(features)
        return projected

