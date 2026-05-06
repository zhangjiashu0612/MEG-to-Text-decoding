"""Contrastive losses for MEG → embedding alignment.

We use InfoNCE where similarity is Pearson correlation between predicted Ẑ and
target Z, computed across the (D, T) tensor flattened per sample.

For each anchor (predicted segment) we have:
    - 1 positive: the matching ground-truth embedding segment
    - K negatives: other targets in the batch + extra random samples drawn from
      the negative buffer

This implements equation (1) of Wang et al. (ICASSP 2024).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def pearson_corr(a: torch.Tensor, b: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Pearson correlation between flattened a and b.

    a, b: shape (..., F) where F is the feature dim to correlate over.
    Returns: shape (...), one correlation per leading index.
    """
    a = a - a.mean(dim=-1, keepdim=True)
    b = b - b.mean(dim=-1, keepdim=True)
    num = (a * b).sum(dim=-1)
    den = torch.linalg.vector_norm(a, dim=-1) * torch.linalg.vector_norm(b, dim=-1)
    return num / den.clamp(min=eps)


class InfoNCELoss(nn.Module):
    """Contrastive InfoNCE.

    Args:
        temperature: scaling factor τ in exp(sim/τ)
        similarity:  "pearson" | "cosine"
    """

    def __init__(self, temperature: float = 0.1, similarity: str = "pearson"):
        super().__init__()
        self.temperature = temperature
        self.similarity = similarity

    def forward(
        self,
        pred: torch.Tensor,         # (B, D, T)
        target: torch.Tensor,       # (B, D, T)
        extra_negatives: torch.Tensor | None = None,   # (N, D, T) targets from other batches
    ) -> tuple[torch.Tensor, dict]:
        B = pred.size(0)
        # Flatten (D, T) → F per sample
        a = pred.reshape(B, -1)                                  # (B, F)
        b = target.reshape(B, -1)                                # (B, F)

        if extra_negatives is not None and extra_negatives.numel() > 0:
            n = extra_negatives.reshape(extra_negatives.size(0), -1)  # (N, F)
            cand = torch.cat([b, n], dim=0)                       # (B+N, F)
        else:
            cand = b                                              # (B, F)

        # Similarity matrix (B, B+N)
        if self.similarity == "pearson":
            a_c = a - a.mean(dim=-1, keepdim=True)
            c_c = cand - cand.mean(dim=-1, keepdim=True)
            a_n = F.normalize(a_c, dim=-1)
            c_n = F.normalize(c_c, dim=-1)
            sim = a_n @ c_n.t()
        elif self.similarity == "cosine":
            sim = F.normalize(a, dim=-1) @ F.normalize(cand, dim=-1).t()
        else:
            raise ValueError(f"Unknown similarity {self.similarity!r}")

        sim = sim / self.temperature
        labels = torch.arange(B, device=pred.device)              # diagonal = positives

        loss = F.cross_entropy(sim, labels)

        with torch.no_grad():
            top1 = (sim.argmax(dim=-1) == labels).float().mean()
            top5 = (sim.topk(min(5, sim.size(-1)), dim=-1).indices == labels.unsqueeze(-1)) \
                       .any(dim=-1).float().mean()

        metrics = {
            "loss": loss.detach(),
            "top1_acc_inbatch": top1,
            "top5_acc_inbatch": top5,
            "n_negatives": torch.tensor(sim.size(-1) - 1, device=pred.device),
        }
        return loss, metrics
