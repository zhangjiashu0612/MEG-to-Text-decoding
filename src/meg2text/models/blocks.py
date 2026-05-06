"""Building blocks for the CWER encoder."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class DilatedConvBlock(nn.Module):
    """Wang/Défossez-style residual block.

    Two dilated 1D convs with BatchNorm + GELU + dropout, plus a GLU gate
    on the second conv (doubled channels then halved by torch.glu).
    """

    def __init__(
        self,
        channels: int,
        kernel_size: int = 3,
        dilation: int = 1,
        dropout: float = 0.3,
    ):
        super().__init__()
        pad = (kernel_size - 1) * dilation // 2
        self.conv1 = nn.Conv1d(
            channels, channels, kernel_size,
            padding=pad, dilation=dilation,
        )
        self.bn1 = nn.BatchNorm1d(channels)
        self.act1 = nn.GELU()
        self.drop1 = nn.Dropout(dropout)

        self.conv2 = nn.Conv1d(
            channels, channels * 2, kernel_size,
            padding=pad, dilation=dilation,
        )
        self.bn2 = nn.BatchNorm1d(channels * 2)
        self.drop2 = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        h = self.drop1(self.act1(self.bn1(self.conv1(x))))
        h = self.drop2(self.bn2(self.conv2(h)))
        h = F.glu(h, dim=1)            # halves channels back to `channels`
        return residual + h


class SubjectLayer(nn.Module):
    """Per-subject linear remix of channels (Défossez-style).

    Implemented as an embedding of (n_subjects, C, C) matrices applied via
    bmm. Initialised to identity for stable training.
    """

    def __init__(self, n_subjects: int, channels: int, init: str = "identity"):
        super().__init__()
        if init == "identity":
            init_w = torch.eye(channels).unsqueeze(0).repeat(n_subjects, 1, 1)
            init_w = init_w + 0.01 * torch.randn_like(init_w)
        elif init == "random":
            init_w = 0.05 * torch.randn(n_subjects, channels, channels)
        else:
            raise ValueError(f"Unknown subject_layer_init={init!r}")
        self.weight = nn.Parameter(init_w)             # (S, C, C)

    def forward(self, x: torch.Tensor, subject_idx: torch.Tensor) -> torch.Tensor:
        # x: (B, C, T); subject_idx: (B,)
        W = self.weight[subject_idx]                    # (B, C, C)
        return torch.bmm(W, x)
