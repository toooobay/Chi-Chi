"""Our emotion head that sits on top of the frozen WavLM Base+.

    learned softmax weights over the 13 hidden states  ->  weighted sum
    -> (mean pooling over time, done before or inside)  ->  MLP  ->  6 logits

Mean pooling and the weighted sum are both linear, so it doesn't matter which
one comes first. Pooling each layer first (the cached features) gives the same
vector as pooling after the weighted sum (the live ONNX model). That's why
training on cached features still matches what the app does.
"""
from __future__ import annotations

import torch
from torch import nn


class EmotionHead(nn.Module):
    def __init__(self, n_layers: int = 13, dim: int = 768, hidden: int = 256,
                 n_classes: int = 6, dropout: float = 0.2):
        super().__init__()
        self.layer_logits = nn.Parameter(torch.zeros(n_layers))
        self.mlp = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, n_classes),
        )
        self.config = dict(n_layers=n_layers, dim=dim, hidden=hidden, n_classes=n_classes, dropout=dropout)

    def layer_weights(self) -> torch.Tensor:
        return torch.softmax(self.layer_logits, dim=0)

    def forward(self, pooled_layers: torch.Tensor) -> torch.Tensor:
        """pooled_layers: (B, 13, 768) mean-pooled hidden states."""
        w = self.layer_weights().view(1, -1, 1)
        return self.mlp((w * pooled_layers).sum(dim=1))


class WavLMEmotion(nn.Module):
    """Raw 16 kHz audio (1, T) -> 6 logits. We use this for the ONNX export."""

    def __init__(self, wavlm, head: EmotionHead, normalize: bool):
        super().__init__()
        self.wavlm = wavlm
        self.head = head
        self.normalize = normalize

    def forward(self, input_values: torch.Tensor) -> torch.Tensor:
        x = input_values
        if self.normalize:  # does the same as do_normalize in the Hugging Face feature extractor
            x = (x - x.mean(dim=-1, keepdim=True)) / torch.sqrt(x.var(dim=-1, keepdim=True, unbiased=False) + 1e-7)
        out = self.wavlm(x, output_hidden_states=True)
        hs = torch.stack(out.hidden_states, dim=1)   # (B, 13, T, 768)
        return self.head(hs.mean(dim=2))
