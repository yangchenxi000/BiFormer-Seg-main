import torch
import torch.nn as nn


class IoUPredictor(nn.Module):
    def __init__(self, token_dim: int = 256, hidden_dim: int = 512, multi_token: bool = True):
        super().__init__()
        self.multi_token = multi_token
        self.predictor = nn.Sequential(
            nn.LayerNorm(token_dim),
            nn.Linear(token_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        if tokens.dim() == 2:
            tokens = tokens.unsqueeze(1)  
        if tokens.dim() != 3:
            raise ValueError(f"tokens must be [B,D] or [B,N,D], got {tuple(tokens.shape)}")

        logits = self.predictor(tokens).squeeze(-1)  
        scores = torch.sigmoid(logits)

        if self.multi_token:
            return scores  
        else:
            return scores.mean(dim=1)  


class IoUSelector(nn.Module):
    def __init__(self, top_k: int = 1):
        super().__init__()
        self.top_k = top_k

    def forward(self, iou_scores: torch.Tensor, mask_preds: torch.Tensor) -> torch.Tensor:
        if iou_scores.dim() != 2:
            raise ValueError(f"iou_scores must be [B,N], got {tuple(iou_scores.shape)}")
        if mask_preds.dim() != 4:
            raise ValueError(f"mask_preds must be [B,N,H,W], got {tuple(mask_preds.shape)}")

        B, N, H, W = mask_preds.shape
        if iou_scores.shape[0] != B or iou_scores.shape[1] != N:
            raise ValueError(f"shape mismatch: iou_scores {tuple(iou_scores.shape)} vs mask_preds {tuple(mask_preds.shape)}")

        k = min(self.top_k, N)
        topk_idx = torch.topk(iou_scores, k, dim=1, largest=True, sorted=False).indices  # [B,k]

        batch_idx = torch.arange(B, device=mask_preds.device).unsqueeze(1).expand(B, k)  # [B,k]
        selected = mask_preds[batch_idx, topk_idx]  

        return selected.mean(dim=1, keepdim=True)  
