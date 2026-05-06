"""Segment-level retrieval evaluation (Wang Table 1).

Given a trained CWER model and a held-out test set, we:
  1. reconstruct continuous embeddings Ẑ_t for each test trial
  2. cut Ẑ and Z into non-overlapping segments of length d ∈ {3, 5, 10} s
  3. compute Pearson correlation between every reconstructed segment and every
     true segment in the candidate pool
  4. report top-K accuracy and rank accuracy
"""
from __future__ import annotations

import logging
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from ..data.dataset import MEGTextDataset, TrialRecord, collate
from ..models.cwer import CWEREncoder

log = logging.getLogger(__name__)


@dataclass
class RetrievalResult:
    duration_s: float
    n_segments: int
    top_k: int
    top_k_acc: float
    rank_acc: float


# --------------------------------------------------------------------------- #

@torch.no_grad()
def reconstruct_test_trials(
    model: CWEREncoder,
    test_trials: list[TrialRecord],
    subject_to_idx: dict[str, int],
    *,
    segment_seconds: float,
    stim_response_lag_s: float,
    embedding_lowpass_hz: float | None,
    batch_size: int,
    device: str,
) -> dict[str, dict[str, np.ndarray]]:
    """Reconstruct full continuous embeddings for each test trial.

    Returns dict keyed by trial_id with {pred, true, sample_rate}.
    """
    model.eval()
    out: dict[str, dict[str, np.ndarray]] = {}

    for trial in tqdm(test_trials, desc="Reconstructing"):
        # Build a non-overlapping dataset over this single trial only
        ds = MEGTextDataset(
            trials=[trial],
            subject_to_idx=subject_to_idx,
            segment_seconds=segment_seconds,
            segment_overlap=0.0,
            stim_response_lag_s=stim_response_lag_s,
            embedding_lowpass_hz=embedding_lowpass_hz,
        )
        loader = DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=collate)

        seg_samples = int(round(segment_seconds * ds.sample_rate()))
        n_segments = len(ds)
        # We rebuild stitched (D, T) tensors
        D = model.embedding_dim
        T = n_segments * seg_samples
        pred_full = np.zeros((D, T), dtype=np.float32)
        true_full = np.zeros((D, T), dtype=np.float32)

        cursor = 0
        for batch in loader:
            meg = batch["meg"].to(device)
            sid = batch["subject_idx"].to(device)
            tgt = batch["embedding"]
            pred = model(meg, sid).cpu().numpy()  # (B, D, T_seg)

            for i in range(pred.shape[0]):
                pred_full[:, cursor:cursor + seg_samples] = pred[i]
                true_full[:, cursor:cursor + seg_samples] = tgt[i].numpy()
                cursor += seg_samples

        out[trial.trial_id] = {
            "pred": pred_full[:, :cursor],
            "true": true_full[:, :cursor],
            "sample_rate": np.float32(ds.sample_rate()),
        }
    return out


# --------------------------------------------------------------------------- #

def evaluate_retrieval(
    reconstructions: dict[str, dict[str, np.ndarray]],
    *,
    durations_s: list[float],
    top_k: int,
    max_segments: int = 1000,
    rng_seed: int = 0,
) -> list[RetrievalResult]:
    """Compute Wang's segment-level metrics across all reconstructed trials."""
    results: list[RetrievalResult] = []
    rng = np.random.default_rng(rng_seed)

    # Concatenate all trials into one giant (D, T_total) array for convenience
    sr = float(next(iter(reconstructions.values()))["sample_rate"])
    pred_all = np.concatenate([v["pred"] for v in reconstructions.values()], axis=1)
    true_all = np.concatenate([v["true"] for v in reconstructions.values()], axis=1)

    for d in durations_s:
        seg_samples = int(round(d * sr))
        n_total = pred_all.shape[1] // seg_samples
        if n_total < 2:
            log.warning(f"Not enough samples for duration={d}s; skipping.")
            continue

        # Trim to n_total * seg_samples
        P = pred_all[:, :n_total * seg_samples].reshape(pred_all.shape[0], n_total, seg_samples)
        T = true_all[:, :n_total * seg_samples].reshape(true_all.shape[0], n_total, seg_samples)
        # Move segment dim to front: (n_total, D*T)
        P = P.transpose(1, 0, 2).reshape(n_total, -1)
        T = T.transpose(1, 0, 2).reshape(n_total, -1)

        # Cap candidate pool size to keep N×N memory reasonable
        if n_total > max_segments:
            idx = rng.choice(n_total, size=max_segments, replace=False)
            P = P[idx]; T = T[idx]; n_total = max_segments

        # Pearson correlation matrix (n_total × n_total)
        P_n = _zscore(P)
        T_n = _zscore(T)
        corr = (P_n @ T_n.T) / P.shape[1]

        # Top-K
        topk = np.argpartition(-corr, top_k, axis=1)[:, :top_k]
        diag = np.arange(n_total)
        hit = np.any(topk == diag[:, None], axis=1)
        topk_acc = float(hit.mean())

        # Rank accuracy = 1 - (rank - 1) / (n - 1)
        ranks = (-corr).argsort(axis=1).argsort(axis=1)[diag, diag]      # rank of true
        rank_acc = 1.0 - (ranks.astype(float)) / max(1, n_total - 1)
        rank_acc_mean = float(rank_acc.mean())

        results.append(RetrievalResult(
            duration_s=float(d),
            n_segments=int(n_total),
            top_k=int(top_k),
            top_k_acc=topk_acc,
            rank_acc=rank_acc_mean,
        ))
        log.info(f"  d={d}s | N={n_total} | top-{top_k} acc={topk_acc:.3f} | "
                 f"rank acc={rank_acc_mean:.3f}")

    return results


def _zscore(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    m = x.mean(axis=1, keepdims=True)
    s = x.std(axis=1, keepdims=True) + eps
    return (x - m) / s
