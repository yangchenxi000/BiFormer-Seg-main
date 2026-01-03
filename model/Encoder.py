import os
import torch
import torch.nn as nn
from typing import Any, Dict, List, Tuple, Union, Optional

from mmcv.cnn import build_norm_layer
from mmcv.cnn.bricks import DropPath
from mmcv.runner import BaseModule


def select_mscan_cfg(cfg):
    levels = {
        "tiny":  ([32, 64, 160, 256],  [3, 3, 5, 2],   0.1),
        "small": ([64, 128, 320, 512], [2, 2, 4, 2],   0.1),
        "base":  ([64, 128, 320, 512], [3, 3, 12, 3],  0.1),
        "large": ([64, 128, 320, 512], [3, 5, 27, 3],  0.3),
    }
    dims, depths, drop_path = levels[cfg.mscan]
    init_cfg = dict(type="Pretrained", checkpoint=getattr(cfg, "mscan_checkpoint", ""))
    return dims, depths, init_cfg, drop_path


class DepthwiseConv(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.conv = nn.Conv2d(dim, dim, 3, padding=1, groups=dim)

    def forward(self, x):
        return self.conv(x)


class MLPBlock(BaseModule):
    def __init__(self, in_dim: int, hidden_dim: Optional[int] = None, out_dim: Optional[int] = None, drop: float = 0.0):
        super().__init__()
        out_dim = out_dim or in_dim
        hidden_dim = hidden_dim or in_dim
        self.mlp = nn.Sequential(
            nn.Conv2d(in_dim, hidden_dim, 1),
            DepthwiseConv(hidden_dim),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Conv2d(hidden_dim, out_dim, 1),
            nn.Dropout(drop),
        )

    def forward(self, x):
        return self.mlp(x)


class PatchEmbedding(BaseModule):
    def __init__(self, in_ch: int, out_ch: int, norm_cfg):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Conv2d(in_ch, out_ch // 2, 3, 2, 1),
            build_norm_layer(norm_cfg, out_ch // 2)[1],
            nn.GELU(),
            nn.Conv2d(out_ch // 2, out_ch, 3, 2, 1),
            build_norm_layer(norm_cfg, out_ch)[1],
        )

    def forward(self, x):
        x = self.proj(x)
        _, _, H, W = x.size()
        return x, x.flatten(2).transpose(1, 2), H, W


class ConvAttention(BaseModule):
    def __init__(self, dim: int):
        super().__init__()
        self.depth = nn.Conv2d(dim, dim, 5, padding=2, groups=dim)
        self.conv7x7 = nn.Sequential(
            nn.Conv2d(dim, dim, (1, 7), padding=(0, 3), groups=dim),
            nn.Conv2d(dim, dim, (7, 1), padding=(3, 0), groups=dim),
        )
        self.conv11x11 = nn.Sequential(
            nn.Conv2d(dim, dim, (1, 11), padding=(0, 5), groups=dim),
            nn.Conv2d(dim, dim, (11, 1), padding=(5, 0), groups=dim),
        )
        self.conv21x21 = nn.Sequential(
            nn.Conv2d(dim, dim, (1, 21), padding=(0, 10), groups=dim),
            nn.Conv2d(dim, dim, (21, 1), padding=(10, 0), groups=dim),
        )
        self.project = nn.Conv2d(dim, dim, 1)

    def forward(self, x):
        residual = x
        x = self.depth(x)
        x = x + self.conv7x7(x) + self.conv11x11(x) + self.conv21x21(x)
        x = self.project(x)
        return x * residual


class MSBlock(BaseModule):
    def __init__(
        self,
        dim: int,
        mlp_ratio: float = 4.0,
        drop: float = 0.0,
        drop_path: float = 0.0,
        norm_cfg: Dict[str, Any] = dict(type="SyncBN", requires_grad=True),
    ):
        super().__init__()
        self.norm1 = build_norm_layer(norm_cfg, dim)[1]
        self.attn = ConvAttention(dim)
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()

        self.norm2 = build_norm_layer(norm_cfg, dim)[1]
        self.mlp = MLPBlock(dim, int(dim * mlp_ratio), drop=drop)

        self.scale1 = nn.Parameter(torch.ones(dim))
        self.scale2 = nn.Parameter(torch.ones(dim))

    def forward(self, x, H, W):
        B, N, C = x.shape
        x = x.transpose(1, 2).view(B, C, H, W)

        x = x + self.drop_path(self.scale1.view(1, -1, 1, 1) * self.attn(self.norm1(x)))
        x = x + self.drop_path(self.scale2.view(1, -1, 1, 1) * self.mlp(self.norm2(x)))

        return x.flatten(2).transpose(1, 2)


class Stage(BaseModule):
    def __init__(self, idx: int, in_ch: int, out_ch: int, depth: int, mlp_ratio: float, dpr, norm_cfg):
        super().__init__()
        self.patch_embed = PatchEmbedding(in_ch, out_ch, norm_cfg)
        self.blocks = nn.ModuleList(
            [MSBlock(out_ch, mlp_ratio, drop_path=dpr[i], norm_cfg=norm_cfg) for i in range(depth)]
        )
        self.norm = nn.LayerNorm(out_ch)

    def forward(self, x):
        x, tokens, H, W = self.patch_embed(x)
        for blk in self.blocks:
            tokens = blk(tokens, H, W)
        x = self.norm(tokens).transpose(1, 2).reshape(x.shape[0], -1, H, W)
        return x


def _extract_state_dict(ckpt: Any) -> Dict[str, torch.Tensor]:
    if isinstance(ckpt, dict):
        for k in ["state_dict", "model", "model_state_dict", "net", "backbone"]:
            if k in ckpt and isinstance(ckpt[k], dict):
                return ckpt[k]
        if all(isinstance(v, torch.Tensor) for v in ckpt.values()):
            return ckpt
    raise ValueError("Unsupported checkpoint format: cannot locate a valid state_dict.")


def _strip_prefix(state: Dict[str, torch.Tensor], prefixes: Tuple[str, ...]) -> Dict[str, torch.Tensor]:
    new_state = {}
    for k, v in state.items():
        nk = k
        for p in prefixes:
            if nk.startswith(p):
                nk = nk[len(p):]
        new_state[nk] = v
    return new_state


def load_mscan_checkpoint(model: nn.Module, ckpt_path: str, verbose: bool = True) -> Tuple[List[str], List[str]]:
    if not ckpt_path:
        return [], []
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"mscan_checkpoint not found: {ckpt_path}")

    ckpt = torch.load(ckpt_path, map_location="cpu")
    state = _extract_state_dict(ckpt)
    state = _strip_prefix(state, prefixes=("module.", "backbone.", "encoder.", "model."))

    missing, unexpected = model.load_state_dict(state, strict=False)
    if verbose:
        print(f"[MSCAN] Loaded ckpt: {ckpt_path}")
        print(f"[MSCAN] Missing keys: {len(missing)} | Unexpected keys: {len(unexpected)}")
    return list(missing), list(unexpected)


class MSCANEncoder(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        dims, depths, init_cfg, drop_path = select_mscan_cfg(cfg)

        self.stages = nn.ModuleList()
        dpr = torch.linspace(0, drop_path, sum(depths)).tolist()

        cur = 0
        in_ch = 3
        for i in range(len(dims)):
            stage = Stage(
                i, in_ch, dims[i], depths[i], 4,
                dpr[cur:cur + depths[i]],
                dict(type="SyncBN", requires_grad=True),
            )
            self.stages.append(stage)
            in_ch = dims[i]
            cur += depths[i]

        self._dims = dims
        self._depths = depths
        self._init_cfg = init_cfg 

    def forward(self, x) -> List[torch.Tensor]:
        feats: List[torch.Tensor] = []
        for stage in self.stages:
            x = stage(x)
            feats.append(x)   
        return feats


class ImageEncoderWithCrossAttentionFusion(nn.Module):
    def __init__(
        self,
        mscan: str = "base",
        mscan_checkpoint: str = "",
        out_index: int = -1,                
        return_multi_scale: bool = False,   
        verbose_ckpt: bool = True,
    ):
        super().__init__()

        class _Cfg:
            pass

        cfg = _Cfg()
        cfg.mscan = mscan
        cfg.mscan_checkpoint = mscan_checkpoint

        dims, _, _, _ = select_mscan_cfg(cfg)

        self.backbone = MSCANEncoder(cfg)
        self.out_index = out_index
        self.return_multi_scale = return_multi_scale
        if out_index < 0:
            self.out_channels = dims[len(dims) + out_index]
        else:
            self.out_channels = dims[out_index]
        self.out_channels_list = dims
        if mscan_checkpoint:
            load_mscan_checkpoint(self.backbone, mscan_checkpoint, verbose=verbose_ckpt)

    def forward(self, x: torch.Tensor, return_dict: bool = False):
        feats = self.backbone(x)  

        if return_dict:
            image_embed = feats[self.out_index]             
            cnn_feats = feats[:-1] if len(feats) > 1 else [] 
            return {
                "image_embed": image_embed,
                "cnn_feats": cnn_feats,
                "multi_scale": feats,
                "out_index": self.out_index,
                "out_channels": self.out_channels,
            }

        if self.return_multi_scale:
            return feats
        return feats[self.out_index]


__all__ = ["select_mscan_cfg", "MSCANEncoder", "ImageEncoderWithCrossAttentionFusion"]
