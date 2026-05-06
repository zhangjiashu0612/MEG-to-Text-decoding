"""Preprocess raw MEG-MASC BIDS data into per-trial caches.

For each subject × session × task we produce:
    cache/meg/sub-XX/ses-Y/sub-XX_ses-Y_task-Z.npz
        - meg          : float32  (n_channels, n_samples)
        - sample_rate  : float
        - channel_names: list[str]
    cache/meg/sub-XX/ses-Y/sub-XX_ses-Y_task-Z_events.parquet
        - one row per word, columns = [onset, duration, word, kind]
            kind ∈ {"story", "wordlist"}.

Pipeline per recording:
    1. Read with mne_bids.read_raw_bids
    2. Pick MEG channels only
    3. Notch filter (line noise)
    4. Bandpass (highpass to lowpass)
    5. Optional ICA (remove EOG-correlated components)
    6. Resample to target rate
    7. Z-score per channel and clip
    8. Parse events.tsv → word table
    9. Write cache files
"""
from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# Subject discovery
# --------------------------------------------------------------------------- #

def discover_subjects(bids_root: str | Path) -> list[str]:
    bids_root = Path(bids_root)
    subs = sorted(p.name.removeprefix("sub-") for p in bids_root.glob("sub-*") if p.is_dir())
    if not subs:
        raise FileNotFoundError(f"No sub-* directories found under {bids_root}")
    return subs


def resolve_subjects(spec: str | list[str], bids_root: str | Path) -> list[str]:
    if isinstance(spec, str) and spec == "all":
        return discover_subjects(bids_root)
    if isinstance(spec, list):
        return [str(s).zfill(2) for s in spec]
    raise ValueError(f"Unrecognised subjects spec: {spec!r}")


# --------------------------------------------------------------------------- #
# Per-trial preprocessing
# --------------------------------------------------------------------------- #

def preprocess_one(
    bids_root: str | Path,
    subject: str,
    session: int,
    task: int,
    out_dir: str | Path,
    *,
    highpass_hz: float,
    lowpass_hz: float,
    notch_hz: list[float],
    resample_hz: int,
    apply_ica: bool,
    ica_n_components: int,
    ica_random_state: int,
    zscore_per_channel: bool,
    clamp_std: float,
    drop_word_lists: bool,
    overwrite: bool = False,
) -> Path | None:
    """Preprocess a single (subject, session, task) recording and write a .npz."""
    import mne
    import mne_bids

    out_dir = Path(out_dir) / f"sub-{subject}" / f"ses-{session}"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"sub-{subject}_ses-{session}_task-{task}.npz"
    events_path = out_dir / f"sub-{subject}_ses-{session}_task-{task}_events.parquet"

    if out_path.exists() and events_path.exists() and not overwrite:
        log.debug(f"[skip] {out_path} already exists")
        return out_path

    bids_path = mne_bids.BIDSPath(
        subject=subject,
        session=str(session),
        task=str(task),
        datatype="meg",
        suffix="meg",
        root=str(bids_root),
    )
    # Try a few extensions; MEG-MASC is KIT (.con) packaged in BIDS
    raw = None
    for ext in (".con", ".fif", ".ds", ".sqd"):
        try:
            bp = bids_path.copy().update(extension=ext)
            if bp.fpath.exists() if hasattr(bp, "fpath") else False:
                raw = mne_bids.read_raw_bids(bp, verbose="ERROR")
                break
        except Exception:  # noqa: BLE001
            continue
    if raw is None:
        # Fallback: let mne_bids find it itself
        raw = mne_bids.read_raw_bids(bids_path, verbose="ERROR")

    raw.load_data(verbose="ERROR")
    raw.pick_types(meg=True, eeg=False, eog=False, stim=False, ref_meg=False)

    # Notch
    if notch_hz:
        raw.notch_filter(np.asarray(notch_hz, dtype=float), verbose="ERROR")

    # Bandpass
    raw.filter(highpass_hz, lowpass_hz, verbose="ERROR")

    # ICA
    if apply_ica:
        try:
            ica = mne.preprocessing.ICA(
                n_components=ica_n_components,
                random_state=ica_random_state,
                method="fastica",
                max_iter="auto",
            )
            ica.fit(raw, verbose="ERROR")
            # Heuristic EOG detection — MEG-MASC has no EOG channels, so use frontal MEG
            # as a proxy. If find_bads_eog fails (no EOG), skip rejection.
            try:
                eog_idx, _ = ica.find_bads_eog(raw, ch_name=None, verbose="ERROR")
                ica.exclude = eog_idx
            except Exception:  # noqa: BLE001
                ica.exclude = []
            raw = ica.apply(raw, verbose="ERROR")
        except Exception as e:  # noqa: BLE001
            log.warning(f"ICA failed for sub-{subject} ses-{session} task-{task}: {e}")

    # Resample
    if int(raw.info["sfreq"]) != int(resample_hz):
        raw.resample(resample_hz, verbose="ERROR")

    data = raw.get_data().astype(np.float32)  # (n_ch, n_samples)
    sfreq = float(raw.info["sfreq"])
    ch_names = list(raw.info["ch_names"])

    if zscore_per_channel:
        mean = data.mean(axis=1, keepdims=True)
        std = data.std(axis=1, keepdims=True) + 1e-8
        data = (data - mean) / std
        if clamp_std and clamp_std > 0:
            data = np.clip(data, -clamp_std, clamp_std)

    # Save MEG
    np.savez_compressed(
        out_path,
        meg=data,
        sample_rate=np.float32(sfreq),
        channel_names=np.asarray(ch_names),
    )

    # Events: parse the BIDS events.tsv directly (more reliable than reading
    # via mne, which may collapse word-level events).
    events_tsv = bids_path.copy().update(suffix="events", extension=".tsv").fpath
    df_events = _parse_word_events(events_tsv, drop_word_lists=drop_word_lists)
    df_events.to_parquet(events_path, index=False)

    return out_path


def _parse_word_events(events_tsv: Path, *, drop_word_lists: bool) -> pd.DataFrame:
    """Return a DataFrame with columns: onset, duration, word, kind.

    MEG-MASC events.tsv schema (per the BIDS validation):
        onset, duration, trial_type, value, sample, kind, word, ...
    Different versions of the dataset include slightly different columns; we
    fall back to common alternatives.
    """
    df = pd.read_csv(events_tsv, sep="\t")
    df.columns = [c.strip() for c in df.columns]

    word_col = next((c for c in ("word", "trial_type", "value") if c in df.columns), None)
    if word_col is None:
        raise KeyError(f"No word column found in {events_tsv}; cols={df.columns.tolist()}")

    # Detect "kind" of event (story vs random word list)
    if "kind" in df.columns:
        kind = df["kind"].astype(str)
    else:
        # Heuristic: word lists often have a separate trial_type marker; if absent,
        # everything is "story".
        kind = pd.Series(["story"] * len(df))

    out = pd.DataFrame({
        "onset":    df["onset"].astype(float).values,
        "duration": df["duration"].astype(float).fillna(0.0).values
                    if "duration" in df.columns else np.zeros(len(df), dtype=float),
        "word":     df[word_col].astype(str).values,
        "kind":     kind.values,
    })

    # Drop NaN / non-word events (sound onsets, fixation, etc.)
    out = out[out["word"].apply(_looks_like_word)].reset_index(drop=True)

    if drop_word_lists:
        out = out[out["kind"].str.lower().str.startswith("story")].reset_index(drop=True)

    return out


_WORD_RE = re.compile(r"^[A-Za-z][A-Za-z'’\-]*$")

def _looks_like_word(s: str) -> bool:
    if not isinstance(s, str):
        return False
    s = s.strip()
    return bool(s) and bool(_WORD_RE.match(s))


# --------------------------------------------------------------------------- #
# Batch driver
# --------------------------------------------------------------------------- #

def run_preprocessing(cfg) -> list[Path]:
    """Top-level entry point used by scripts/01_preprocess.py."""
    paths = cfg.paths
    data = cfg.data
    bids_root = Path(paths.bids_root)

    subjects = resolve_subjects(data.subjects, bids_root)
    log.info(f"Preprocessing {len(subjects)} subjects → {paths.meg_cache}")

    written: list[Path] = []
    for sub in subjects:
        for ses in data.sessions:
            for task in data.tasks:
                try:
                    out = preprocess_one(
                        bids_root=bids_root,
                        subject=sub,
                        session=int(ses),
                        task=int(task),
                        out_dir=paths.meg_cache,
                        highpass_hz=float(data.highpass_hz),
                        lowpass_hz=float(data.lowpass_hz),
                        notch_hz=list(data.notch_hz),
                        resample_hz=int(data.resample_hz),
                        apply_ica=bool(data.apply_ica),
                        ica_n_components=int(data.ica_n_components),
                        ica_random_state=int(data.ica_random_state),
                        zscore_per_channel=bool(data.zscore_per_channel),
                        clamp_std=float(data.clamp_std),
                        drop_word_lists=bool(data.drop_word_lists),
                    )
                    if out is not None:
                        written.append(out)
                        log.info(f"  ✓ sub-{sub} ses-{ses} task-{task}")
                except FileNotFoundError as e:
                    log.warning(f"  · sub-{sub} ses-{ses} task-{task} not found ({e})")
                except Exception as e:  # noqa: BLE001
                    log.error(f"  ✗ sub-{sub} ses-{ses} task-{task}: {e}")

    log.info(f"Done. {len(written)} recordings cached.")
    return written
