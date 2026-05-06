"""Smoke tests — verifies model + loss shapes with synthetic data.

Run:
    pytest tests/test_smoke.py -v
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from meg2text.data.dataset import build_continuous_embedding
from meg2text.models.cwer import CWEREncoder
from meg2text.models.losses import InfoNCELoss


def test_cwer_forward_shape():
    B, C, T = 4, 208, 480
    n_subjects = 3
    model = CWEREncoder(
        in_channels=C, n_subjects=n_subjects,
        hidden_dim=64, embedding_dim=128, n_blocks=2, dropout=0.0,
    )
    meg = torch.randn(B, C, T)
    sid = torch.randint(0, n_subjects, (B,))
    out = model(meg, sid)
    assert out.shape == (B, 128, T), f"got {out.shape}"


def test_transformer_backbone_forward():
    B, C, T = 2, 64, 240
    model = CWEREncoder(
        in_channels=C, n_subjects=2,
        backbone="transformer",
        hidden_dim=64, embedding_dim=64, n_blocks=2, dropout=0.0,
        n_heads=4, ff_mult=2, n_tx_layers=2,
    )
    out = model(torch.randn(B, C, T), torch.zeros(B, dtype=torch.long))
    assert out.shape == (B, 64, T)


def test_subject_layer_identity_init():
    """Identity init should make output ≈ input on a single subject after spatial conv."""
    from meg2text.models.blocks import SubjectLayer
    sl = SubjectLayer(n_subjects=1, channels=32, init="identity")
    x = torch.randn(2, 32, 100)
    out = sl(x, torch.zeros(2, dtype=torch.long))
    # With identity init + 0.01 noise, correlation should be very high
    corr = torch.corrcoef(torch.stack([x.flatten(), out.flatten()]))[0, 1]
    assert corr > 0.99, f"identity init broken, corr={corr}"


def test_infonce_loss_decreases_for_correct_pairs():
    loss_fn = InfoNCELoss(temperature=0.1, similarity="pearson")
    B, D, T = 8, 64, 100
    target = torch.randn(B, D, T)
    # Perfect prediction → low loss
    loss_perfect, m_perfect = loss_fn(target, target)
    # Random → higher loss
    loss_rand, m_rand = loss_fn(torch.randn(B, D, T), target)
    assert loss_perfect < loss_rand, (loss_perfect, loss_rand)
    assert m_perfect["top1_acc_inbatch"] >= m_rand["top1_acc_inbatch"]


def test_continuous_embedding_carry_forward():
    embeddings = np.array([[1, 2], [3, 4], [5, 6]], dtype=np.float32)  # 3 words × D=2
    onsets    = np.array([0.0, 1.0, 2.5])
    offsets   = np.array([0.5, 1.5, 3.0])
    z = build_continuous_embedding(
        embeddings=embeddings,
        onsets=onsets,
        offsets=offsets,
        n_samples=300,    # at sample_rate=100, total 3 seconds
        sample_rate=100.0,
        fill="carry_forward",
    )
    assert z.shape == (2, 300)
    # Sample at t=0.25s should equal first word's embedding
    assert np.allclose(z[:, 25], embeddings[0])
    # Sample at t=0.7s (gap, after first word) should carry forward first word
    assert np.allclose(z[:, 70], embeddings[0])


if __name__ == "__main__":
    test_cwer_forward_shape()
    test_transformer_backbone_forward()
    test_subject_layer_identity_init()
    test_infonce_loss_decreases_for_correct_pairs()
    test_continuous_embedding_carry_forward()
    print("All smoke tests passed ✓")
