import torch
import torch.nn as nn
from typing import Tuple


class CrossAttentionBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int = 8, gated: bool = False, attn_dropout: float = 0.0, ffn_dropout: float = 0.0):
        super().__init__()
        self.attn = nn.MultiheadAttention(embed_dim=dim, num_heads=num_heads, dropout=attn_dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(dim)

        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Dropout(ffn_dropout),
            nn.Linear(dim * 4, dim),
            nn.Dropout(ffn_dropout),
        )
        self.norm2 = nn.LayerNorm(dim)

        self.gated = gated
        if gated:
            self.gate = nn.Sequential(nn.Linear(dim, dim), nn.Sigmoid())

    def forward(self, query: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        attn_out, _ = self.attn(query, context, context, need_weights=False)
        if self.gated:
            attn_out = self.gate(query) * attn_out
        x = self.norm1(query + attn_out)
        x = self.norm2(x + self.ffn(x))
        return x


class BidirectionalCrossAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int = 8, gated: bool = True, attn_dropout: float = 0.0, ffn_dropout: float = 0.0):
        super().__init__()
        self.token_to_image = CrossAttentionBlock(dim, num_heads=num_heads, gated=gated, attn_dropout=attn_dropout, ffn_dropout=ffn_dropout)
        self.image_to_token = CrossAttentionBlock(dim, num_heads=num_heads, gated=gated, attn_dropout=attn_dropout, ffn_dropout=ffn_dropout)

    def forward(self, token_feat: torch.Tensor, image_feat: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        token_out = self.token_to_image(token_feat, image_feat)
        image_out = self.image_to_token(image_feat, token_feat)
        return token_out, image_out


class CrossAttentionFusionStage(nn.Module):
    def __init__(self, dim: int, num_heads: int = 8, gated: bool = True, attn_dropout: float = 0.0, ffn_dropout: float = 0.0):
        super().__init__()
        self.attn = BidirectionalCrossAttention(dim, num_heads=num_heads, gated=gated, attn_dropout=attn_dropout, ffn_dropout=ffn_dropout)

    def forward(self, tokens: torch.Tensor, image_tokens: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.attn(tokens, image_tokens)


class MultiStageFusion(nn.Module):
    def __init__(self, dim: int, depth: int = 4, num_heads: int = 8, gated: bool = True, attn_dropout: float = 0.0, ffn_dropout: float = 0.0):
        super().__init__()
        self.stages = nn.ModuleList(
            [CrossAttentionFusionStage(dim=dim, num_heads=num_heads, gated=gated, attn_dropout=attn_dropout, ffn_dropout=ffn_dropout) for _ in range(depth)]
        )

    def forward(self, tokens: torch.Tensor, image_tokens: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        for stage in self.stages:
            tokens, image_tokens = stage(tokens, image_tokens)
        return tokens, image_tokens
