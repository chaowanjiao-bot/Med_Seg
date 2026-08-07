from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .prior_encoder import LightweightSlicePriorEncoder, MobileSAMAdapter


def _make_norm3d(channels: int, norm_type: str = "group", num_groups: int = 8) -> nn.Module:
    if norm_type == "group":
        groups = min(num_groups, channels)
        while channels % groups != 0 and groups > 1:
            groups -= 1
        return nn.GroupNorm(groups, channels)
    if norm_type == "instance":
        return nn.InstanceNorm3d(channels, affine=True)
    if norm_type == "batch":
        return nn.BatchNorm3d(channels)
    raise ValueError(f"Unsupported 3D norm type: {norm_type}")


class ConvBlock3D(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride=(1, 1, 1),
        dropout_p: float = 0.0,
        norm_type: str = "group",
        norm_groups: int = 8,
    ) -> None:
        super().__init__()
        layers = [
            nn.Conv3d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1),
            _make_norm3d(out_channels, norm_type=norm_type, num_groups=norm_groups),
            nn.GELU(),
        ]
        if dropout_p > 0:
            layers.append(nn.Dropout3d(dropout_p))
        layers.extend(
            [
                nn.Conv3d(out_channels, out_channels, kernel_size=3, padding=1),
                _make_norm3d(out_channels, norm_type=norm_type, num_groups=norm_groups),
                nn.GELU(),
            ]
        )
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class PriorFusionModule(nn.Module):
    def __init__(self, image_dim: int, prior_dim: int, norm_type: str = "group", norm_groups: int = 8) -> None:
        super().__init__()
        self.prior_proj = nn.Conv3d(prior_dim, image_dim, kernel_size=1)
        self.gate = nn.Sequential(
            nn.Conv3d(image_dim * 2, image_dim, kernel_size=1),
            _make_norm3d(image_dim, norm_type=norm_type, num_groups=norm_groups),
            nn.Sigmoid(),
        )
        self.mix = nn.Sequential(
            nn.Conv3d(image_dim * 2, image_dim, kernel_size=1),
            _make_norm3d(image_dim, norm_type=norm_type, num_groups=norm_groups),
            nn.GELU(),
        )

    def forward(self, image_feat: torch.Tensor, prior_feat: torch.Tensor) -> torch.Tensor:
        prior_feat = self.prior_proj(prior_feat)
        merged = torch.cat([image_feat, prior_feat], dim=1)
        gate = self.gate(merged)
        fused = image_feat + gate * prior_feat
        return self.mix(torch.cat([fused, prior_feat], dim=1))


class TokenTransformer3D(nn.Module):
    def __init__(self, feature_dim: int, num_heads: int = 4, num_layers: int = 2) -> None:
        super().__init__()
        layer = nn.TransformerEncoderLayer(
            d_model=feature_dim,
            nhead=num_heads,
            dim_feedforward=feature_dim * 4,
            dropout=0.1,
            activation="gelu",
            batch_first=True
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, d, h, w = x.shape
        tokens = x.flatten(2).transpose(1, 2)
        tokens = self.encoder(tokens)
        return tokens.transpose(1, 2).reshape(b, c, d, h, w)


class SAM2D3DPriorFusionNet(nn.Module):
    def __init__(
        self,
        feature_dim: int = 64,
        num_classes: int = 1,
        use_mobile_sam: bool = False,
        mobile_sam_checkpoint: str = "",
        mobile_sam_trainable: bool = False,
        mobile_sam_input_size: int = 256,
        mobile_sam_finetune_mode: str = "last_layers",
        mobile_sam_trainable_layers: int = 1,
        dropout_p: float = 0.0,
        norm_type: str = "group",
        norm_groups: int = 8,
    ) -> None:
        super().__init__()
        base_dim = feature_dim
        mid_dim = feature_dim * 2
        high_dim = feature_dim * 4
        if use_mobile_sam:
            self.slice_encoder = MobileSAMAdapter(
                feature_dim=base_dim,
                checkpoint=mobile_sam_checkpoint,
                trainable=mobile_sam_trainable,
                input_size=mobile_sam_input_size,
                finetune_mode=mobile_sam_finetune_mode,
                trainable_layers=mobile_sam_trainable_layers,
            )
        else:
            self.slice_encoder = LightweightSlicePriorEncoder(feature_dim=base_dim)

        block_kwargs = {"dropout_p": dropout_p, "norm_type": norm_type, "norm_groups": norm_groups}
        self.enc1 = ConvBlock3D(1, base_dim, **block_kwargs)
        self.enc2 = ConvBlock3D(base_dim, mid_dim, stride=(1, 2, 2), **block_kwargs)
        self.enc3 = ConvBlock3D(mid_dim, high_dim, stride=(1, 2, 2), **block_kwargs)
        self.fusion2 = PriorFusionModule(mid_dim, base_dim, norm_type=norm_type, norm_groups=norm_groups)
        self.fusion3 = PriorFusionModule(high_dim, base_dim, norm_type=norm_type, norm_groups=norm_groups)
        self.bottleneck = ConvBlock3D(high_dim, high_dim, **block_kwargs)
        self.context_pool = nn.AvgPool3d(kernel_size=(2, 4, 4), stride=(2, 4, 4))
        self.transformer = TokenTransformer3D(high_dim)
        self.up2 = nn.Sequential(
            nn.ConvTranspose3d(high_dim, mid_dim, kernel_size=(1, 2, 2), stride=(1, 2, 2)),
            _make_norm3d(mid_dim, norm_type=norm_type, num_groups=norm_groups),
            nn.GELU(),
        )
        self.dec2 = ConvBlock3D(mid_dim * 2, mid_dim, **block_kwargs)
        self.up1 = nn.Sequential(
            nn.ConvTranspose3d(mid_dim, base_dim, kernel_size=(1, 2, 2), stride=(1, 2, 2)),
            _make_norm3d(base_dim, norm_type=norm_type, num_groups=norm_groups),
            nn.GELU(),
        )
        self.dec1 = ConvBlock3D(base_dim * 2, base_dim, **block_kwargs)
        self.head = nn.Conv3d(base_dim, num_classes, kernel_size=1)
        self.aux_head2 = nn.Conv3d(mid_dim, num_classes, kernel_size=1)
        self.aux_head3 = nn.Conv3d(high_dim, num_classes, kernel_size=1)
        self.projection_head = nn.Sequential(
            nn.Conv3d(high_dim, high_dim, kernel_size=1),
            nn.GELU(),
            nn.Conv3d(high_dim, high_dim, kernel_size=1),
        )

    def encode_slice_prior(self, volume: torch.Tensor) -> torch.Tensor:
        b, _, d, h, w = volume.shape
        slices = volume.permute(0, 2, 1, 3, 4).reshape(b * d, 1, h, w)
        slice_features = self.slice_encoder(slices)
        _, c, hs, ws = slice_features.shape
        prior = slice_features.reshape(b, d, c, hs, ws).permute(0, 2, 1, 3, 4)
        return prior

    def forward(self, volume: torch.Tensor) -> dict[str, torch.Tensor]:
        prior_feat = self.encode_slice_prior(volume)

        enc1 = self.enc1(volume)
        enc2 = self.enc2(enc1)
        prior2 = F.interpolate(prior_feat, size=enc2.shape[-3:], mode="trilinear", align_corners=False)
        enc2 = self.fusion2(enc2, prior2)

        enc3 = self.enc3(enc2)
        prior3 = F.interpolate(prior_feat, size=enc3.shape[-3:], mode="trilinear", align_corners=False)
        enc3 = self.fusion3(enc3, prior3)

        bottleneck = self.bottleneck(enc3)
        pooled = self.context_pool(bottleneck)
        contextual = self.transformer(pooled)
        contextual = F.interpolate(
            contextual,
            size=bottleneck.shape[-3:],
            mode="trilinear",
            align_corners=False,
        )
        contextual = bottleneck + contextual
        up2 = self.up2(contextual)
        if up2.shape[-3:] != enc2.shape[-3:]:
            up2 = F.interpolate(up2, size=enc2.shape[-3:], mode="trilinear", align_corners=False)
        dec2 = self.dec2(torch.cat([up2, enc2], dim=1))

        up1 = self.up1(dec2)
        if up1.shape[-3:] != enc1.shape[-3:]:
            up1 = F.interpolate(up1, size=enc1.shape[-3:], mode="trilinear", align_corners=False)
        dec1 = self.dec1(torch.cat([up1, enc1], dim=1))

        logits = self.head(dec1)
        aux_logits = [
            F.interpolate(self.aux_head2(dec2), size=logits.shape[-3:], mode="trilinear", align_corners=False),
            F.interpolate(self.aux_head3(contextual), size=logits.shape[-3:], mode="trilinear", align_corners=False),
        ]
        proj = self.projection_head(contextual)
        return {
            "logits": logits,
            "aux_logits": aux_logits,
            "features": contextual,
            "proj_features": proj,
            "prior": prior_feat,
        }
