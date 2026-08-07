from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .network import ConvBlock3D, TokenTransformer3D, _make_norm3d
from .prior_encoder import LightweightSlicePriorEncoder, MobileSAMAdapter


class ResidualConvBlock3D(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride=(1, 1, 1),
        dropout_p: float = 0.0,
        norm_type: str = "instance",
        norm_groups: int = 8,
    ) -> None:
        super().__init__()
        self.conv1 = nn.Conv3d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1)
        self.norm1 = _make_norm3d(out_channels, norm_type=norm_type, num_groups=norm_groups)
        self.conv2 = nn.Conv3d(out_channels, out_channels, kernel_size=3, padding=1)
        self.norm2 = _make_norm3d(out_channels, norm_type=norm_type, num_groups=norm_groups)
        self.act = nn.GELU()
        self.dropout = nn.Dropout3d(dropout_p) if dropout_p > 0 else nn.Identity()
        if in_channels != out_channels or stride != (1, 1, 1):
            self.shortcut = nn.Sequential(
                nn.Conv3d(in_channels, out_channels, kernel_size=1, stride=stride),
                _make_norm3d(out_channels, norm_type=norm_type, num_groups=norm_groups),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.shortcut(x)
        x = self.act(self.norm1(self.conv1(x)))
        x = self.dropout(x)
        x = self.norm2(self.conv2(x))
        return self.act(x + residual)


class SpatialChannelPriorFusion(nn.Module):
    def __init__(
        self,
        image_dim: int,
        prior_dim: int,
        norm_type: str = "instance",
        norm_groups: int = 8,
    ) -> None:
        super().__init__()
        self.prior_proj = nn.Conv3d(prior_dim, image_dim, kernel_size=1)
        self.channel_gate = nn.Sequential(
            nn.AdaptiveAvgPool3d(1),
            nn.Conv3d(image_dim * 2, max(image_dim // 4, 8), kernel_size=1),
            nn.GELU(),
            nn.Conv3d(max(image_dim // 4, 8), image_dim, kernel_size=1),
            nn.Sigmoid(),
        )
        self.spatial_gate = nn.Sequential(
            nn.Conv3d(image_dim * 2, image_dim // 2, kernel_size=3, padding=1),
            _make_norm3d(image_dim // 2, norm_type=norm_type, num_groups=norm_groups),
            nn.GELU(),
            nn.Conv3d(image_dim // 2, 1, kernel_size=1),
            nn.Sigmoid(),
        )
        self.mix = nn.Sequential(
            nn.Conv3d(image_dim * 3, image_dim, kernel_size=1),
            _make_norm3d(image_dim, norm_type=norm_type, num_groups=norm_groups),
            nn.GELU(),
            nn.Conv3d(image_dim, image_dim, kernel_size=3, padding=1),
            _make_norm3d(image_dim, norm_type=norm_type, num_groups=norm_groups),
            nn.GELU(),
        )

    def forward(self, image_feat: torch.Tensor, prior_feat: torch.Tensor) -> torch.Tensor:
        prior_feat = self.prior_proj(prior_feat)
        merged = torch.cat([image_feat, prior_feat], dim=1)
        channel_gate = self.channel_gate(merged)
        spatial_gate = self.spatial_gate(merged)
        gated_prior = prior_feat * channel_gate * spatial_gate
        fused = image_feat + gated_prior
        return self.mix(torch.cat([image_feat, gated_prior, fused], dim=1))


class DecoderAttentionGate(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.gate = nn.Sequential(
            nn.Conv3d(channels * 2, channels, kernel_size=1),
            nn.GELU(),
            nn.Conv3d(channels, channels, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, decoder_feat: torch.Tensor, skip_feat: torch.Tensor) -> torch.Tensor:
        gate = self.gate(torch.cat([decoder_feat, skip_feat], dim=1))
        return skip_feat * gate


class MultiScaleContextTransformer3D(nn.Module):
    def __init__(
        self,
        channels: int,
        norm_type: str = "instance",
        norm_groups: int = 8,
        num_heads: int = 4,
        num_layers: int = 2,
    ) -> None:
        super().__init__()
        self.pool_global = nn.AvgPool3d(kernel_size=(2, 4, 4), stride=(2, 4, 4))
        self.pool_mid = nn.AvgPool3d(kernel_size=(1, 2, 2), stride=(1, 2, 2))
        self.transformer = TokenTransformer3D(channels, num_heads=num_heads, num_layers=num_layers)
        self.local_refine = ConvBlock3D(
            channels,
            channels,
            dropout_p=0.0,
            norm_type=norm_type,
            norm_groups=norm_groups,
        )
        self.mix = nn.Sequential(
            nn.Conv3d(channels * 3, channels, kernel_size=1),
            _make_norm3d(channels, norm_type=norm_type, num_groups=norm_groups),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        global_context = self.transformer(self.pool_global(x))
        global_context = F.interpolate(global_context, size=x.shape[-3:], mode="trilinear", align_corners=False)
        mid_context = F.interpolate(self.pool_mid(x), size=x.shape[-3:], mode="trilinear", align_corners=False)
        local_context = self.local_refine(x)
        return x + self.mix(torch.cat([global_context, mid_context, local_context], dim=1))


class SAM2D3DPriorFusionNetV2(nn.Module):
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
        norm_type: str = "instance",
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
        self.enc1 = ResidualConvBlock3D(1, base_dim, **block_kwargs)
        self.fusion1 = SpatialChannelPriorFusion(base_dim, base_dim, norm_type=norm_type, norm_groups=norm_groups)
        self.enc2 = ResidualConvBlock3D(base_dim, mid_dim, stride=(1, 2, 2), **block_kwargs)
        self.fusion2 = SpatialChannelPriorFusion(mid_dim, base_dim, norm_type=norm_type, norm_groups=norm_groups)
        self.enc3 = ResidualConvBlock3D(mid_dim, high_dim, stride=(1, 2, 2), **block_kwargs)
        self.fusion3 = SpatialChannelPriorFusion(high_dim, base_dim, norm_type=norm_type, norm_groups=norm_groups)
        self.bottleneck = ResidualConvBlock3D(high_dim, high_dim, **block_kwargs)
        self.context = MultiScaleContextTransformer3D(
            high_dim,
            norm_type=norm_type,
            norm_groups=norm_groups,
        )

        self.up2 = nn.Sequential(
            nn.ConvTranspose3d(high_dim, mid_dim, kernel_size=(1, 2, 2), stride=(1, 2, 2)),
            _make_norm3d(mid_dim, norm_type=norm_type, num_groups=norm_groups),
            nn.GELU(),
        )
        self.att2 = DecoderAttentionGate(mid_dim)
        self.dec2 = ResidualConvBlock3D(mid_dim * 2, mid_dim, **block_kwargs)
        self.up1 = nn.Sequential(
            nn.ConvTranspose3d(mid_dim, base_dim, kernel_size=(1, 2, 2), stride=(1, 2, 2)),
            _make_norm3d(base_dim, norm_type=norm_type, num_groups=norm_groups),
            nn.GELU(),
        )
        self.att1 = DecoderAttentionGate(base_dim)
        self.dec1 = ResidualConvBlock3D(base_dim * 2, base_dim, **block_kwargs)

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
        return slice_features.reshape(b, d, c, hs, ws).permute(0, 2, 1, 3, 4)

    def forward(self, volume: torch.Tensor) -> dict[str, torch.Tensor]:
        prior_feat = self.encode_slice_prior(volume)

        enc1 = self.enc1(volume)
        prior1 = F.interpolate(prior_feat, size=enc1.shape[-3:], mode="trilinear", align_corners=False)
        enc1 = self.fusion1(enc1, prior1)

        enc2 = self.enc2(enc1)
        prior2 = F.interpolate(prior_feat, size=enc2.shape[-3:], mode="trilinear", align_corners=False)
        enc2 = self.fusion2(enc2, prior2)

        enc3 = self.enc3(enc2)
        prior3 = F.interpolate(prior_feat, size=enc3.shape[-3:], mode="trilinear", align_corners=False)
        enc3 = self.fusion3(enc3, prior3)

        bottleneck = self.bottleneck(enc3)
        contextual = self.context(bottleneck)

        up2 = self.up2(contextual)
        if up2.shape[-3:] != enc2.shape[-3:]:
            up2 = F.interpolate(up2, size=enc2.shape[-3:], mode="trilinear", align_corners=False)
        dec2 = self.dec2(torch.cat([up2, self.att2(up2, enc2)], dim=1))

        up1 = self.up1(dec2)
        if up1.shape[-3:] != enc1.shape[-3:]:
            up1 = F.interpolate(up1, size=enc1.shape[-3:], mode="trilinear", align_corners=False)
        dec1 = self.dec1(torch.cat([up1, self.att1(up1, enc1)], dim=1))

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
