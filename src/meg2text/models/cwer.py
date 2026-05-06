"""CWER (Continuous Word Embedding Reconstruction) encoder.

Two backbones provided:
  - "dilated_conv": Wang-style dilated convolutional stack (default; fast, robust)
  - "transformer" : channel-MLP frontend → Transformer encoder over time
"""
from __future__ import annotations

from typing import Literal

import torch
import torch.nn as nn

from .blocks import DilatedConvBlock, SubjectLayer


class CWEREncoder(nn.Module):
    """Maps MEG (B, C, T) → predicted continuous word embedding (B, D, T)."""

    def __init__(
        self,
        in_channels: int,
        n_subjects: int,
        *,
        backbone: Literal["dilated_conv", "transformer"] = "dilated_conv",
        hidden_dim: int = 320,
        embedding_dim: int = 768,
        n_blocks: int = 5,
        kernel_size: int = 3,
        dilation_growth: int = 2,
        dropout: float = 0.3,
        use_subject_layer: bool = True,
        subject_layer_init: str = "identity",
        # transformer-only
        n_heads: int = 8,
        ff_mult: int = 4,
        n_tx_layers: int = 6,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.n_subjects = n_subjects
        self.backbone_name = backbone
        self.embedding_dim = embedding_dim
        self.use_subject_layer = use_subject_layer

        # Spatial mixing: 1×1 conv to lift channels into hidden_dim
        self.spatial = nn.Conv1d(in_channels, hidden_dim, kernel_size=1)

        if use_subject_layer:
            self.subject_layer = SubjectLayer(n_subjects, hidden_dim, init=subject_layer_init)
        else:
            self.subject_layer = None

        if backbone == "dilated_conv":
            blocks = []
            for i in range(n_blocks):
                blocks.append(DilatedConvBlock(
                    channels=hidden_dim,
                    kernel_size=kernel_size,
                    dilation=dilation_growth ** i,
                    dropout=dropout,
                ))
            self.backbone = nn.Sequential(*blocks)
        elif backbone == "transformer":
            enc_layer = nn.TransformerEncoderLayer(
                d_model=hidden_dim,
                nhead=n_heads,
                dim_feedforward=hidden_dim * ff_mult,
                dropout=dropout,
                batch_first=True,
                activation="gelu",
                norm_first=True,
            )
            self.backbone = nn.TransformerEncoder(enc_layer, num_layers=n_tx_layers)
        else:
            raise ValueError(f"Unknown backbone {backbone!r}")

        # Output head: 1×1 → 2D → GELU → 1×1 → D  (Wang's pattern)
        self.head = nn.Sequential(
            nn.Conv1d(hidden_dim, 2 * hidden_dim, kernel_size=1),
            nn.GELU(),
            nn.Conv1d(2 * hidden_dim, embedding_dim, kernel_size=1),
        )

    # ------------------------------------------------------------------ #

    def forward(
        self,
        meg: torch.Tensor,            # (B, C, T)
        subject_idx: torch.Tensor,    # (B,)
    ) -> torch.Tensor:                # (B, D, T)
        x = self.spatial(meg)          # (B, H, T)
        if self.subject_layer is not None:
            x = self.subject_layer(x, subject_idx)

        if self.backbone_name == "dilated_conv":
            x = self.backbone(x)
        else:  # transformer expects (B, T, H)
            x = x.transpose(1, 2)
            x = self.backbone(x)
            x = x.transpose(1, 2)

        return self.head(x)
