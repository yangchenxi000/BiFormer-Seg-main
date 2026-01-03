import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Tuple, Union, Optional

from .token_encoder import TokenPromptEncoder
from .Cross_Fusion import MultiStageFusion
from .Mask_Upsampler import FullMaskDecoder
from .Iou_Predictor import IoUPredictor


class ViTToCNNAttn(nn.Module):
    def __init__(self, dim: int, num_heads: int = 8, attn_dropout: float = 0.0, ffn_dropout: float = 0.0):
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

    def forward(self, cnn_tokens: torch.Tensor, vit_tokens: torch.Tensor) -> torch.Tensor:
        attn_out, _ = self.attn(cnn_tokens, vit_tokens, vit_tokens, need_weights=False)
        x = self.norm1(cnn_tokens + attn_out)
        x = self.norm2(x + self.ffn(x))
        return x


class UnifiedMaskDecoder(nn.Module):
    def __init__(
        self,
        text_model: str = "microsoft/BiomedVLP-CXR-BERT-general",
        token_dim: int = 256,
        fusion_depth: int = 4,
        num_heads: int = 8,
        gated: bool = True,
        iou_predict: bool = True,
        image_in_dim: int = 512,
        output_resolution: Tuple[int, int] = (256, 256),
        num_upsamples: int = 3,
        refine_depth: int = 3,
        freeze_text: bool = True,
        max_length: int = 128,
        dropout: float = 0.0,
        iou_multi_token: bool = True,
        vit2cnn_heads: int = 8,
        vit2cnn_attn_dropout: float = 0.0,
    ):
        super().__init__()
        self.token_dim = token_dim
        self.use_iou = iou_predict
        self.output_resolution = output_resolution

        self.prompt_encoder = TokenPromptEncoder(
            model_name=text_model,
            out_dim=token_dim,
            refine_depth=refine_depth,
            freeze_text=freeze_text,
            max_length=max_length,
            dropout=dropout,
        )

        self.fusion = MultiStageFusion(
            dim=token_dim,
            depth=fusion_depth,
            num_heads=num_heads,
            gated=gated,
            attn_dropout=0.0,
            ffn_dropout=dropout,
        )

        self.vit_to_cnn = ViTToCNNAttn(
            dim=token_dim,
            num_heads=vit2cnn_heads,
            attn_dropout=vit2cnn_attn_dropout,
            ffn_dropout=dropout,
        )

        self.decoder = FullMaskDecoder(
            token_dim=token_dim,
            output_resolution=output_resolution,
            num_upsamples=num_upsamples,
        )

        self.iou_predictor = IoUPredictor(
            token_dim=token_dim,
            hidden_dim=max(2 * token_dim, 512),
            multi_token=iou_multi_token,
        )

        self.img_proj = nn.Identity() if image_in_dim == token_dim else nn.Conv2d(image_in_dim, token_dim, kernel_size=1, bias=False)

        self.cnn_proj: Optional[nn.Module] = None
        self.visual_fuse = nn.Sequential(
            nn.Conv2d(token_dim * 2, token_dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(token_dim),
            nn.GELU(),
        )

    def _pick_vit_and_cnn(self, image_feat: Union[torch.Tensor, Dict[str, torch.Tensor]]) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        if isinstance(image_feat, torch.Tensor):
            return image_feat, None

        vit_map = None
        cnn_map = None

        if "image_embed" in image_feat:
            vit_map = image_feat["image_embed"]
        elif "multi_scale" in image_feat:
            ms = image_feat["multi_scale"]
            if not isinstance(ms, (list, tuple)) or len(ms) < 1:
                raise ValueError("multi_scale must be a non-empty list/tuple of feature maps")
            vit_map = ms[-1]
        else:
            raise KeyError("image_feat dict must contain 'image_embed' or 'multi_scale'")

        if "cnn_feats" in image_feat:
            cf = image_feat["cnn_feats"]
            if isinstance(cf, (list, tuple)) and len(cf) > 0:
                cnn_map = cf[-1]
            else:
                cnn_map = None
        elif "multi_scale" in image_feat:
            ms = image_feat["multi_scale"]
            cnn_map = ms[-2] if isinstance(ms, (list, tuple)) and len(ms) >= 2 else None

        return vit_map, cnn_map

    def _ensure_cnn_proj(self, cnn_in_dim: int):
        if self.cnn_proj is None:
            self.cnn_proj = nn.Conv2d(cnn_in_dim, self.token_dim, kernel_size=1, bias=False)

    def forward(
        self,
        image_feat: Union[torch.Tensor, Dict[str, torch.Tensor]],
        texts: List[str],
        return_dict: bool = False,
    ):
        vit_map, cnn_map = self._pick_vit_and_cnn(image_feat)

        if vit_map.dim() != 4:
            raise ValueError(f"vit_map must be [B,C,H,W], got {tuple(vit_map.shape)}")

        vit_map = self.img_proj(vit_map)
        B, D, H, W = vit_map.shape

        text_tokens = self.prompt_encoder(texts)
        if text_tokens.dim() == 2:
            text_tokens = text_tokens.unsqueeze(1)

        if text_tokens.shape[0] != B:
            raise ValueError(f"text batch {text_tokens.shape[0]} != image batch {B}")
        if text_tokens.shape[1] != 1:
            raise ValueError(f"text_tokens should be [B,1,D], got {tuple(text_tokens.shape)}")
        if text_tokens.shape[-1] != D:
            raise ValueError(f"text dim {text_tokens.shape[-1]} != token_dim {D}")

        vit_tokens = vit_map.flatten(2).permute(0, 2, 1).contiguous()

        fused_tokens, updated_vit_tokens = self.fusion(text_tokens, vit_tokens)

        vit_map_updated = updated_vit_tokens.permute(0, 2, 1).contiguous().view(B, D, H, W)

        if cnn_map is not None:
            if cnn_map.dim() != 4:
                raise ValueError(f"cnn_map must be [B,C,H,W], got {tuple(cnn_map.shape)}")
            if cnn_map.shape[0] != B:
                raise ValueError(f"cnn batch {cnn_map.shape[0]} != image batch {B}")

            self._ensure_cnn_proj(cnn_map.shape[1])
            cnn_map = self.cnn_proj(cnn_map)

            Bc, Dc, Hc, Wc = cnn_map.shape
            cnn_tokens = cnn_map.flatten(2).permute(0, 2, 1).contiguous()

            cnn_tokens_fused = self.vit_to_cnn(cnn_tokens, updated_vit_tokens)

            cnn_map_fused = cnn_tokens_fused.permute(0, 2, 1).contiguous().view(B, D, Hc, Wc)
            if (Hc, Wc) != (H, W):
                cnn_map_fused = F.interpolate(cnn_map_fused, size=(H, W), mode="bilinear", align_corners=False)

            fused_feat_for_conv = self.visual_fuse(torch.cat([vit_map_updated, cnn_map_fused], dim=1))
        else:
            fused_feat_for_conv = vit_map_updated

        mask_logits = self.decoder(fused_feat_for_conv, updated_vit_tokens)

        iou_scores = None
        if self.use_iou:
            iou_scores = self.iou_predictor(fused_tokens)

        if return_dict:
            out = {"mask": mask_logits}
            if iou_scores is not None:
                out["iou"] = iou_scores
            return out

        return mask_logits, iou_scores
