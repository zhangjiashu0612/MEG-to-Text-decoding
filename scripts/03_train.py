#!/usr/bin/env python
"""Train the CWER encoder.

Usage:
    python scripts/03_train.py --config configs/default.yaml
    python scripts/03_train.py --config configs/small.yaml train.batch_size=8
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from meg2text.data.dataset import (
    MEGTextDataset, discover_trials, split_trials,
)
from meg2text.data.preprocess import resolve_subjects
from meg2text.training.trainer import Trainer
from meg2text.utils.config import parse_args_and_load_config, save_config
from meg2text.utils.logging import setup_logging, banner
from meg2text.utils.seed import set_seed


def main() -> int:
    cfg, _ = parse_args_and_load_config()
    log = setup_logging(cfg.paths.log_dir, run_name="train")
    print(banner("03 · CWER training"))
    set_seed(int(cfg.train.seed))

    # Resolve subjects + scan caches
    subjects = resolve_subjects(cfg.data.subjects, cfg.paths.bids_root)
    log.info(f"Subjects in scope ({len(subjects)}): {subjects}")

    trials = discover_trials(
        meg_cache=cfg.paths.meg_cache,
        emb_cache=cfg.paths.emb_cache,
        subjects=subjects,
        sessions=list(cfg.data.sessions),
        tasks=list(cfg.data.tasks),
    )
    if not trials:
        log.error("No cached trials found. Did you run 01_preprocess.py and 02_extract_embeddings.py?")
        return 1
    log.info(f"Discovered {len(trials)} trials.")

    # Build subject index map
    subject_to_idx = {s: i for i, s in enumerate(sorted({t.subject for t in trials}))}
    cfg.model.n_subjects = len(subject_to_idx)
    log.info(f"n_subjects = {len(subject_to_idx)}")

    # Splits
    train_trials, val_trials, test_trials = split_trials(
        trials,
        test_session=int(cfg.data.test_session),
        val_fraction=float(cfg.data.val_fraction),
        seed=int(cfg.train.seed),
    )
    log.info(f"Splits: train={len(train_trials)} val={len(val_trials)} test={len(test_trials)}")

    # Datasets
    train_ds = MEGTextDataset(
        trials=train_trials,
        subject_to_idx=subject_to_idx,
        segment_seconds=float(cfg.data.segment_seconds),
        segment_overlap=float(cfg.data.segment_overlap),
        stim_response_lag_s=float(cfg.data.stim_response_lag_s),
        embedding_lowpass_hz=float(cfg.data.filter_for_embedding_hz),
    )
    val_ds = MEGTextDataset(
        trials=val_trials if val_trials else train_trials[:1],
        subject_to_idx=subject_to_idx,
        segment_seconds=float(cfg.data.segment_seconds),
        segment_overlap=0.0,
        stim_response_lag_s=float(cfg.data.stim_response_lag_s),
        embedding_lowpass_hz=float(cfg.data.filter_for_embedding_hz),
    )

    if int(cfg.model.in_channels) <= 0:
        cfg.model.in_channels = train_ds.n_channels()
    log.info(f"in_channels = {cfg.model.in_channels}")

    save_config(cfg, Path(cfg.paths.ckpt_dir) / "resolved_config.yaml")

    trainer = Trainer(cfg, train_ds, val_ds, n_subjects=len(subject_to_idx))
    best_ckpt = trainer.train()
    if best_ckpt:
        log.info(f"Best checkpoint: {best_ckpt}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
