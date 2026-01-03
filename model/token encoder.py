import torch
import torch.nn as nn
from transformers import AutoTokenizer, AutoModel
from typing import List


class FrozenBertTextEncoder(nn.Module):
    def __init__(self, model_name: str, out_dim: int, freeze: bool = True, max_length: int = 128):
        super().__init__()
        self.model = AutoModel.from_pretrained(model_name)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.out_proj = nn.Linear(self.model.config.hidden_size, out_dim)
        self.max_length = max_length
        self.freeze = freeze

        if freeze:
            self.model.eval()
            for p in self.model.parameters():
                p.requires_grad = False

    def forward(self, texts: List[str]) -> torch.Tensor:
        device = self.out_proj.weight.device
        tokens = self.tokenizer(
            texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.max_length,
        )
        tokens = {k: v.to(device) for k, v in tokens.items()}

        if self.freeze:
            with torch.no_grad():
                output = self.model(**tokens)
        else:
            output = self.model(**tokens)

        cls_repr = output.last_hidden_state[:, 0, :]
        return self.out_proj(cls_repr)


class PromptTokenRefiner(nn.Module):
    def __init__(self, dim: int, num_layers: int = 3, dropout: float = 0.0):
        super().__init__()
        layers = []
        for _ in range(num_layers):
            layers.append(nn.LayerNorm(dim))
            layers.append(nn.Linear(dim, dim))
            layers.append(nn.GELU())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
        self.refiner = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.refiner(x)


class TokenPromptEncoder(nn.Module):
    def __init__(
        self,
        model_name: str = "microsoft/BiomedVLP-CXR-BERT-general",
        out_dim: int = 256,
        refine_depth: int = 3,
        freeze_text: bool = True,
        max_length: int = 128,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.text_encoder = FrozenBertTextEncoder(model_name=model_name, out_dim=out_dim, freeze=freeze_text, max_length=max_length)
        self.refiner = PromptTokenRefiner(dim=out_dim, num_layers=refine_depth, dropout=dropout)

    def forward(self, texts: List[str]) -> torch.Tensor:
        base = self.text_encoder(texts)
        refined = self.refiner(base)
        return refined.unsqueeze(1)
