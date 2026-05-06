"""Dataset class.

Each sample is a 4-second MEG segment paired with a same-length sequence of
contextual word embeddings. Word embeddings are placed at their corresponding
time slots; gaps (silence between words) are filled by repeating the most recent
embedding (Wang's "fill in" strategy) — this gives a continuous target signal.

Items returned by __getitem__:
    {
        "meg":         FloatTensor (C, T)
        "embedding":   FloatTensor (D, T)
        "subject_idx": LongTensor  ()
        "trial_id":    str
        "t_start_s":   float
    }
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import h5py
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

log = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# Trial registry
# --------------------------------------------------------------------------- #

@dataclass
class TrialRecord:
    subject: str
    session: int
    task: int
    meg_path: Path
    emb_path: Path

    @property
    def trial_id(self) -> str:
        return f"sub-{self.subject}_ses-{self.session}_task-{self.task}"


def discover_trials(meg_cache: str | Path,
                     emb_cache: str | Path,
                     subjects: list[str] | None = None,
                     sessions: list[int] | None = None,
                     tasks: list[int] | None = None,
                     ) -> list[TrialRecord]:
    meg_cache = Path(meg_cache)
    emb_cache = Path(emb_cache)
    out: list[TrialRecord] = []
    for npz in sorted(meg_cache.rglob("sub-*_ses-*_task-*.npz")):
        # Parse identifiers from filename
        stem = npz.stem  # sub-XX_ses-Y_task-Z
        parts = dict(p.split("-", 1) for p in stem.split("_"))
        sub = parts["sub"]
        ses = int(parts["ses"])
        task = int(parts["task"])

        if subjects is not None and sub not in subjects:
            continue
        if sessions is not None and ses not in sessions:
            continue
        if tasks is not None and task not in tasks:
            continue

        # Mirror to emb_cache
        rel = npz.relative_to(meg_cache).with_suffix(".h5")
        emb = emb_cache / rel
        if not emb.exists():
            log.warning(f"Missing embedding cache for {npz} (expected {emb})")
            continue

        out.append(TrialRecord(sub, ses, task, npz, emb))
    return out


# --------------------------------------------------------------------------- #
# Splitting
# --------------------------------------------------------------------------- #

def split_trials(trials: list[TrialRecord],
                 test_session: int,
                 val_fraction: float,
                 seed: int = 42,
                 ) -> tuple[list[TrialRecord], list[TrialRecord], list[TrialRecord]]:
    """Hold out one entire session as test; carve val out of train trials randomly.

    Per-subject random val sampling keeps val balanced across subjects.
    """
    test = [t for t in trials if t.session == test_session]
    train_pool = [t for t in trials if t.session != test_session]

    rng = np.random.default_rng(seed)
    by_sub: dict[str, list[TrialRecord]] = {}
    for t in train_pool:
        by_sub.setdefault(t.subject, []).append(t)

    train, val = [], []
    for sub, lst in by_sub.items():
        idx = rng.permutation(len(lst))
        n_val = max(1, int(round(len(lst) * val_fraction))) if len(lst) > 1 else 0
        val.extend([lst[i] for i in idx[:n_val]])
        train.extend([lst[i] for i in idx[n_val:]])
    return train, val, test


# --------------------------------------------------------------------------- #
# Building continuous embedding targets
# --------------------------------------------------------------------------- #

def build_continuous_embedding(
    embeddings: np.ndarray,    # (n_words, D)
    onsets: np.ndarray,        # (n_words,) seconds
    offsets: np.ndarray,       # (n_words,) seconds
    n_samples: int,
    sample_rate: float,
    *,
    fill: str = "carry_forward",
) -> np.ndarray:
    """Place per-word embeddings at their time slots → (D, n_samples).

    `fill` controls how to populate samples that fall outside any word window:
        - "zero"           : leave as 0
        - "carry_forward"  : repeat the previous word's embedding (Wang-style)
    """
    if embeddings.ndim != 2:
        raise ValueError(f"embeddings must be (n, D), got shape {embeddings.shape}")
    n_words, dim = embeddings.shape
    z = np.zeros((dim, n_samples), dtype=np.float32)
    if n_words == 0:
        return z

    last = None
    last_end = 0
    for i in range(n_words):
        s = int(round(onsets[i] * sample_rate))
        e = int(round(offsets[i] * sample_rate))
        s = max(0, min(s, n_samples))
        e = max(s + 1, min(max(e, s + 1), n_samples))

        if fill == "carry_forward" and last is not None and last_end < s:
            z[:, last_end:s] = last[:, None]

        z[:, s:e] = embeddings[i, :, None]
        last = embeddings[i]
        last_end = e

    if fill == "carry_forward" and last is not None and last_end < n_samples:
        z[:, last_end:] = last[:, None]

    return z


# --------------------------------------------------------------------------- #
# Dataset
# --------------------------------------------------------------------------- #

class MEGTextDataset(Dataset):
    """A dataset of fixed-length MEG segments paired with continuous embeddings.

    The dataset is constructed lazily: __getitem__ memmaps the .npz/.h5 cache
    files and slices a window. We pre-compute the (trial_idx, start_sample)
    index list at __init__.
    """

    def __init__(
        self,
        trials: list[TrialRecord],
        subject_to_idx: dict[str, int],
        *,
        segment_seconds: float,
        segment_overlap: float,
        stim_response_lag_s: float,
        embedding_lowpass_hz: float | None = None,
    ):
        super().__init__()
        if not trials:
            raise ValueError("Empty trial list passed to MEGTextDataset")
        self.trials = trials
        self.subject_to_idx = subject_to_idx
        self.segment_seconds = float(segment_seconds)
        self.segment_overlap = float(segment_overlap)
        self.stim_response_lag_s = float(stim_response_lag_s)
        self.embedding_lowpass_hz = embedding_lowpass_hz

        # Precompute per-trial geometry and segment index list
        self._trial_meta: list[dict] = []
        self._index: list[tuple[int, int]] = []  # (trial_idx, start_sample)

        for ti, t in enumerate(trials):
            with np.load(t.meg_path, allow_pickle=False) as arch:
                n_ch, n_samples = arch["meg"].shape
                sfreq = float(arch["sample_rate"])
            self._trial_meta.append(
                dict(n_channels=n_ch, n_samples=n_samples, sample_rate=sfreq)
            )

            seg_samples = int(round(self.segment_seconds * sfreq))
            stride = max(1, int(round(seg_samples * (1.0 - self.segment_overlap))))
            for start in range(0, n_samples - seg_samples + 1, stride):
                self._index.append((ti, start))

        log.info(f"MEGTextDataset: {len(trials)} trials, {len(self._index)} segments, "
                 f"seg_seconds={self.segment_seconds}, overlap={self.segment_overlap}")

    # ------------------------------------------------------------------ #

    def __len__(self) -> int:
        return len(self._index)

    def n_channels(self) -> int:
        return self._trial_meta[0]["n_channels"]

    def sample_rate(self) -> float:
        return self._trial_meta[0]["sample_rate"]

    # ------------------------------------------------------------------ #

    def _load_meg(self, ti: int) -> tuple[np.ndarray, float]:
        """Memmap-friendly load. We open + close per item to avoid fd leaks."""
        path = self.trials[ti].meg_path
        with np.load(path, allow_pickle=False) as arch:
            return np.asarray(arch["meg"]), float(arch["sample_rate"])

    def _load_embeddings(self, ti: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        path = self.trials[ti].emb_path
        with h5py.File(path, "r") as f:
            return (
                np.asarray(f["embeddings"][:], dtype=np.float32),
                np.asarray(f["onsets_s"][:],   dtype=np.float64),
                np.asarray(f["offsets_s"][:],  dtype=np.float64),
            )

    # ------------------------------------------------------------------ #

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor | str | float]:
        ti, start = self._index[idx]
        trial = self.trials[ti]
        meta = self._trial_meta[ti]
        sfreq = meta["sample_rate"]
        seg_samples = int(round(self.segment_seconds * sfreq))

        # MEG window (account for stim-response lag: shift start backward)
        lag_samples = int(round(self.stim_response_lag_s * sfreq))
        meg_start = start + lag_samples
        meg_end = meg_start + seg_samples

        meg, _ = self._load_meg(ti)
        if meg_end > meg.shape[1]:
            # Pad last segment with zeros if running off the end
            pad = meg_end - meg.shape[1]
            seg = np.zeros((meg.shape[0], seg_samples), dtype=np.float32)
            seg[:, :seg_samples - pad] = meg[:, meg_start:meg.shape[1]]
        else:
            seg = meg[:, meg_start:meg_end]

        # Build target embedding for the same window (in stimulus time, no lag)
        embeddings, onsets, offsets = self._load_embeddings(ti)
        win_t0 = start / sfreq
        win_t1 = (start + seg_samples) / sfreq
        # Subset words that overlap the window
        in_win = (offsets >= win_t0) & (onsets <= win_t1)
        sub_emb = embeddings[in_win]
        sub_on  = onsets[in_win]  - win_t0
        sub_off = offsets[in_win] - win_t0

        emb_seq = build_continuous_embedding(
            embeddings=sub_emb,
            onsets=sub_on,
            offsets=sub_off,
            n_samples=seg_samples,
            sample_rate=sfreq,
            fill="carry_forward",
        )

        # Optional low-pass on continuous embedding (matches MEG bandwidth)
        if self.embedding_lowpass_hz is not None:
            emb_seq = _lowpass_continuous(emb_seq, sfreq, self.embedding_lowpass_hz)

        return {
            "meg":         torch.from_numpy(np.ascontiguousarray(seg)).float(),
            "embedding":   torch.from_numpy(np.ascontiguousarray(emb_seq)).float(),
            "subject_idx": torch.tensor(self.subject_to_idx[trial.subject], dtype=torch.long),
            "trial_id":    trial.trial_id,
            "t_start_s":   float(win_t0),
        }


def _lowpass_continuous(x: np.ndarray, sfreq: float, cutoff_hz: float) -> np.ndarray:
    """Apply zero-phase Butterworth low-pass along time axis. (D, T) -> (D, T)."""
    from scipy.signal import butter, filtfilt
    nyq = 0.5 * sfreq
    wn = min(0.99, cutoff_hz / nyq)
    b, a = butter(4, wn, btype="low")
    return filtfilt(b, a, x, axis=-1).astype(np.float32)


# --------------------------------------------------------------------------- #
# Convenience: DataLoader collation
# --------------------------------------------------------------------------- #

def collate(batch: list[dict]) -> dict:
    return {
        "meg":         torch.stack([b["meg"] for b in batch]),
        "embedding":   torch.stack([b["embedding"] for b in batch]),
        "subject_idx": torch.stack([b["subject_idx"] for b in batch]),
        "trial_id":    [b["trial_id"] for b in batch],
        "t_start_s":   torch.tensor([b["t_start_s"] for b in batch], dtype=torch.float32),
    }
