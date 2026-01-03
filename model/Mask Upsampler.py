import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple


class UpsampleDecoderBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.ConvTranspose2d(in_channels, out_channels, kernel_size=2, stride=2),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class MultiScaleDecoder(nn.Module):
    def __init__(self, base_dim: int = 256, num_upsamples: int = 3):
        super().__init__()
        if num_upsamples < 1:
            raise ValueError("num_upsamples must be >= 1")
        ch = base_dim
        ups = []
        for _ in range(num_upsamples):
            nxt = max(ch // 2, 16)
            ups.append(UpsampleDecoderBlock(ch, nxt))
            ch = nxt
        self.ups = nn.Sequential(*ups)
        self.final_conv = nn.Conv2d(ch, 1, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.ups(x)
        return self.final_conv(x)


class AttentionDecoderMaskHead(nn.Module):
    def __init__(self, token_dim: int, output_resolution: Tuple[int, int] = (256, 256)):
        super().__init__()
        self.output_resolution = output_resolution
        self.proj = nn.Sequential(
            nn.LayerNorm(token_dim),
            nn.Linear(token_dim, token_dim),
            nn.GELU(),
            nn.Linear(token_dim, token_dim),
        )
        self.mask_projection = nn.Conv2d(token_dim, 1, kernel_size=1)

    def forward(self, tokens: torch.Tensor, feat_size: Tuple[int, int]) -> torch.Tensor:
        if tokens.dim() != 3:
            raise ValueError(f"tokens must be [B,N,C], got {tuple(tokens.shape)}")
        B, N, C = tokens.shape
        H, W = feat_size
        if H * W != N:
            raise ValueError(f"feat_size {feat_size} implies N={H*W} but got tokens N={N}")
        tokens = self.proj(tokens)
        grid = tokens.permute(0, 2, 1).contiguous().view(B, C, H, W)
        mask_logits = self.mask_projection(grid)
        mask_logits = F.interpolate(mask_logits, size=self.output_resolution, mode="bilinear", align_corners=False)
        return mask_logits


class FullMaskDecoder(nn.Module):
    def __init__(self, token_dim: int = 256, output_resolution: Tuple[int, int] = (256, 256), num_upsamples: int = 3):
        super().__init__()
        self.output_resolution = output_resolution
        self.conv_decoder = MultiScaleDecoder(base_dim=token_dim, num_upsamples=num_upsamples)
        self.token_decoder = AttentionDecoderMaskHead(token_dim, output_resolution)
        self.fusion_conv = nn.Conv2d(2, 1, kernel_size=3, padding=1)

    def forward(self, fused_feat: torch.Tensor, token_feat: torch.Tensor) -> torch.Tensor:
        if fused_feat.dim() != 4:
            raise ValueError(f"fused_feat must be [B,C,H,W], got {tuple(fused_feat.shape)}")
        if token_feat.dim() != 3:
            raise ValueError(f"token_feat must be [B,N,C], got {tuple(token_feat.shape)}")

        pred_conv = self.conv_decoder(fused_feat)
        if pred_conv.shape[-2:] != self.output_resolution:
            pred_conv = F.interpolate(pred_conv, size=self.output_resolution, mode="bilinear", align_corners=False)

        B, C, H, W = fused_feat.shape
        pred_token = self.token_decoder(token_feat, feat_size=(H, W))

        out = torch.cat([pred_conv, pred_token], dim=1)
        return self.fusion_conv(out)
