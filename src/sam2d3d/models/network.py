from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .prior_encoder import LightweightSlicePriorEncoder, MobileSAMAdapter


def _make_norm3d(channels: int, norm_type: str = "batch", num_groups: int = 8) -> nn.Module:
    if norm_type == "batch": return nn.BatchNorm3d(channels)
    if norm_type == "instance": return nn.InstanceNorm3d(channels, affine=True)
    if norm_type == "group":
        groups = min(num_groups, channels)
        while channels % groups and groups > 1: groups -= 1
        return nn.GroupNorm(groups, channels)
    raise ValueError(f"Unsupported norm: {norm_type}")


class ResidualBlock3D(nn.Module):
    def __init__(self, in_channels, out_channels, stride=(1, 1, 1), dropout_p=0.0, norm_type="batch", norm_groups=8):
        super().__init__()
        self.conv1 = nn.Conv3d(in_channels, out_channels, 3, stride=stride, padding=1, bias=False)
        self.norm1 = _make_norm3d(out_channels, norm_type, norm_groups)
        self.conv2 = nn.Conv3d(out_channels, out_channels, 3, padding=1, bias=False)
        self.norm2 = _make_norm3d(out_channels, norm_type, norm_groups)
        self.dropout = nn.Dropout3d(dropout_p) if dropout_p > 0 else nn.Identity()
        self.skip = nn.Identity() if in_channels == out_channels and stride == (1, 1, 1) else nn.Sequential(
            nn.Conv3d(in_channels, out_channels, 1, stride=stride, bias=False),
            _make_norm3d(out_channels, norm_type, norm_groups))

    def forward(self, x):
        identity = self.skip(x)
        x = F.relu(self.norm1(self.conv1(x)), inplace=True)
        x = self.norm2(self.conv2(self.dropout(x)))
        return F.relu(x + identity, inplace=True)


class ConvBlock3D(ResidualBlock3D):
    """Backward-compatible name; aligned blocks are residual."""
    pass


class PriorFusionModule(nn.Module):
    """F_out = Conv-BN-ReLU(F_3D + sigmoid(W_g*[F_3D; V])*V)."""
    def __init__(self, image_dim, prior_dim):
        super().__init__()
        self.prior_proj = nn.Conv3d(prior_dim, image_dim, 1, bias=False)
        self.gate = nn.Conv3d(image_dim * 2, image_dim, 1)
        self.mix = nn.Sequential(nn.Conv3d(image_dim, image_dim, 3, padding=1, bias=False),
                                 nn.BatchNorm3d(image_dim), nn.ReLU(inplace=True))

    def forward(self, image_feat, prior_feat):
        prior_feat = self.prior_proj(prior_feat)
        gate = torch.sigmoid(self.gate(torch.cat([image_feat, prior_feat], dim=1)))
        return self.mix(image_feat + gate * prior_feat)


class TokenTransformer3D(nn.Module):
    def __init__(self, in_dim, embed_dim=256, num_heads=8, num_layers=4, token_grid_dhw=(4, 8, 8), dropout=0.1):
        super().__init__()
        self.token_grid_dhw = tuple(token_grid_dhw)
        self.pool = nn.AdaptiveAvgPool3d(self.token_grid_dhw)
        self.in_proj = nn.Conv3d(in_dim, embed_dim, 1)
        self.positional_encoding = nn.Parameter(torch.zeros(1, embed_dim, *self.token_grid_dhw))
        nn.init.trunc_normal_(self.positional_encoding, std=0.02)
        layer = nn.TransformerEncoderLayer(embed_dim, num_heads, embed_dim * 4, dropout=dropout,
                                           activation="gelu", batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.out_proj = nn.Conv3d(embed_dim, in_dim, 1)

    def forward(self, x):
        size = x.shape[-3:]
        pooled = self.in_proj(self.pool(x)) + self.positional_encoding
        tokens = self.encoder(pooled.flatten(2).transpose(1, 2))
        context = tokens.transpose(1, 2).reshape_as(pooled)
        return F.interpolate(self.out_proj(context), size=size, mode="trilinear", align_corners=False)


class DecoderAttention(nn.Module):
    def __init__(self, decoder_dim, skip_dim):
        super().__init__()
        self.attention = nn.Sequential(nn.Conv3d(decoder_dim + skip_dim, skip_dim, 1, bias=False),
            nn.BatchNorm3d(skip_dim), nn.ReLU(inplace=True), nn.Conv3d(skip_dim, skip_dim, 1), nn.Sigmoid())

    def forward(self, decoder, skip):
        return skip * self.attention(torch.cat([decoder, skip], dim=1))


class MultiScaleContext(nn.Module):
    def __init__(self, channels, out_dim):
        super().__init__()
        self.projections = nn.ModuleList([nn.Conv3d(c, out_dim, 1, bias=False) for c in channels])
        self.fuse = nn.Sequential(nn.Conv3d(out_dim * len(channels), out_dim, 3, padding=1, bias=False),
                                  nn.BatchNorm3d(out_dim), nn.ReLU(inplace=True))

    def forward(self, features, output_size):
        aligned = [F.interpolate(p(x), size=output_size, mode="trilinear", align_corners=False)
                   for p, x in zip(self.projections, features)]
        return self.fuse(torch.cat(aligned, dim=1))


class SAM2D3DPriorFusionNet(nn.Module):
    def __init__(self, feature_dim=64, num_classes=1, use_mobile_sam=False, mobile_sam_checkpoint="",
                 mobile_sam_trainable=False, mobile_sam_input_size=1024, mobile_sam_finetune_mode="last_layers",
                 mobile_sam_trainable_layers=0, dropout_p=0.0, norm_type="batch", norm_groups=8,
                 transformer_embed_dim=256, transformer_heads=8, transformer_layers=4,
                 transformer_token_grid_dhw=(4, 8, 8), use_prior=True, use_pfm=True,
                 fusion_strategy="gated", use_transformer=True, use_decoder_attention=True, use_msc=True):
        super().__init__()
        base, mid, high = feature_dim, feature_dim * 2, feature_dim * 4
        self.use_prior, self.use_pfm, self.fusion_strategy = use_prior, use_pfm, fusion_strategy
        self.use_transformer = use_transformer
        self.use_decoder_attention, self.use_msc = use_decoder_attention, use_msc
        if use_mobile_sam:
            self.slice_encoder = MobileSAMAdapter(base, mobile_sam_checkpoint, mobile_sam_trainable,
                mobile_sam_input_size, mobile_sam_finetune_mode, mobile_sam_trainable_layers)
        else:
            self.slice_encoder = LightweightSlicePriorEncoder(feature_dim=base)
        block = dict(dropout_p=dropout_p, norm_type=norm_type, norm_groups=norm_groups)
        self.enc1 = ResidualBlock3D(1, base, **block)
        self.enc2 = ResidualBlock3D(base, mid, stride=(1, 2, 2), **block)
        self.enc3 = ResidualBlock3D(mid, high, stride=(1, 2, 2), **block)
        self.pfm = PriorFusionModule(high, base)
        self.additive_prior = nn.Conv3d(base, high, 1)
        self.concat_prior = nn.Sequential(nn.Conv3d(high + base, high, 1, bias=False), nn.BatchNorm3d(high), nn.ReLU())
        self.bottleneck = ResidualBlock3D(high, high, **block)
        self.transformer = TokenTransformer3D(high, transformer_embed_dim, transformer_heads,
                                              transformer_layers, transformer_token_grid_dhw, dropout_p)
        self.up2, self.up1 = nn.Conv3d(high, mid, 1), nn.Conv3d(mid, base, 1)
        self.da2, self.da1 = DecoderAttention(mid, mid), DecoderAttention(base, base)
        self.dec2, self.dec1 = ResidualBlock3D(mid * 2, mid, **block), ResidualBlock3D(base * 2, base, **block)
        self.msc = MultiScaleContext((high, mid, base), base)
        self.head = nn.Conv3d(base, num_classes, 1)
        self.aux_head2, self.aux_head3 = nn.Conv3d(mid, num_classes, 1), nn.Conv3d(high, num_classes, 1)
        self.projection_head = nn.Sequential(nn.Conv3d(high, high, 1), nn.ReLU(), nn.Conv3d(high, high, 1))

    def encode_slice_prior(self, volume):
        b, _, d, h, w = volume.shape
        slices = volume.permute(0, 2, 1, 3, 4).reshape(b * d, 1, h, w)
        features = self.slice_encoder(slices)
        _, c, hs, ws = features.shape
        return features.reshape(b, d, c, hs, ws).permute(0, 2, 1, 3, 4)

    def _fuse(self, image, prior):
        prior = F.interpolate(prior, size=image.shape[-3:], mode="trilinear", align_corners=False)
        if not self.use_pfm or self.fusion_strategy == "additive": return image + self.additive_prior(prior)
        if self.fusion_strategy == "concatenation": return self.concat_prior(torch.cat([image, prior], dim=1))
        if self.fusion_strategy != "gated": raise ValueError(f"Unsupported fusion strategy: {self.fusion_strategy}")
        return self.pfm(image, prior)

    def forward(self, volume):
        prior = self.encode_slice_prior(volume) if self.use_prior else None
        e1 = self.enc1(volume); e2 = self.enc2(e1); e3 = self.enc3(e2)
        e3 = self._fuse(e3, prior) if prior is not None else e3
        bottleneck = self.bottleneck(e3)
        context = bottleneck + self.transformer(bottleneck) if self.use_transformer else bottleneck
        u2 = F.interpolate(self.up2(context), size=e2.shape[-3:], mode="trilinear", align_corners=False)
        s2 = self.da2(u2, e2) if self.use_decoder_attention else e2
        d2 = self.dec2(torch.cat([u2, s2], dim=1))
        u1 = F.interpolate(self.up1(d2), size=e1.shape[-3:], mode="trilinear", align_corners=False)
        s1 = self.da1(u1, e1) if self.use_decoder_attention else e1
        d1 = self.dec1(torch.cat([u1, s1], dim=1))
        decoded = d1 + self.msc([context, d2, d1], d1.shape[-3:]) if self.use_msc else d1
        logits = self.head(decoded)
        aux = [F.interpolate(self.aux_head2(d2), size=logits.shape[-3:], mode="trilinear", align_corners=False),
               F.interpolate(self.aux_head3(context), size=logits.shape[-3:], mode="trilinear", align_corners=False)]
        return {"logits": logits, "aux_logits": aux, "features": context,
                "proj_features": self.projection_head(context), "prior": prior}

