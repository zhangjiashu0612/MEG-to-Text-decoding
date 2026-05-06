#!/usr/bin/env python
"""Evaluate trained CWER on segment-level retrieval (Wang Table 1 style).

Usage:
    python scripts/04_evaluate.py --config configs/default.yaml \
        --checkpoint checkpoints/best.pt
"""
from __future__ import annotations

import json
import sys
from dataclasses import asdict
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from meg2text.data.dataset import discover_trials, split_trials
from meg2text.data.preprocess import resolve_subjects
from meg2text.evaluation.retrieval import evaluate_retrieval, reconstruct_test_trials
from meg2text.models.cwer import CWEREncoder
from meg2text.utils.config import parse_args_and_load_config
from meg2text.utils.logging import setup_logging, banner
from meg2text.utils.seed import set_seed


def main() -> int:
    cfg, args = parse_args_and_load_config(extra_args=[
        ("--checkpoint", dict(type=str, required=True)),
        ("--output",     dict(type=str, default=None)),
    ])
    log = setup_logging(cfg.paths.log_dir, run_name="eval")
    print(banner("04 · Segment-level retrieval evaluation"))
    set_seed(int(cfg.train.seed))

    subjects = resolve_subjects(cfg.data.subjects, cfg.paths.bids_root)
    trials = discover_trials(
        meg_cache=cfg.paths.meg_cache,
        emb_cache=cfg.paths.emb_cache,
        subjects=subjects,
        sessions=list(cfg.data.sessions),
        tasks=list(cfg.data.tasks),
    )
    subject_to_idx = {s: i for i, s in enumerate(sorted({t.subject for t in trials}))}
    _, _, test_trials = split_trials(
        trials,
        test_session=int(cfg.data.test_session),
        val_fraction=float(cfg.data.val_fraction),
        seed=int(cfg.train.seed),
    )
    log.info(f"{len(test_trials)} test trials.")

    # Load model
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    state = ckpt["model_state"]
    in_channels = state["spatial.weight"].shape[1]   # infer from checkpoint
    n_subjects = (state["subject_layer.weight"].shape[0]
                  if "subject_layer.weight" in state else 1)

    model = CWEREncoder(
        in_channels=in_channels,
        n_subjects=n_subjects,
        backbone=cfg.model.backbone,
        hidden_dim=int(cfg.model.hidden_dim),
        embedding_dim=int(cfg.model.embedding_dim),
        n_blocks=int(cfg.model.n_blocks),
        kernel_size=int(cfg.model.kernel_size),
        dilation_growth=int(cfg.model.dilation_growth),
        dropout=0.0,
        use_subject_layer=bool(cfg.model.use_subject_layer),
        subject_layer_init=str(cfg.model.subject_layer_init),
        n_heads=int(cfg.model.transformer.n_heads),
        ff_mult=int(cfg.model.transformer.ff_mult),
        n_tx_layers=int(cfg.model.transformer.n_layers),
    ).to(device)
    model.load_state_dict(state)
    log.info(f"Loaded checkpoint: {args.checkpoint} (epoch={ckpt.get('epoch')}, "
             f"val_loss={ckpt.get('val_loss')})")

    # Reconstruct + evaluate
    recons = reconstruct_test_trials(
        model=model,
        test_trials=test_trials,
        subject_to_idx=subject_to_idx,
        segment_seconds=float(cfg.data.segment_seconds),
        stim_response_lag_s=float(cfg.data.stim_response_lag_s),
        embedding_lowpass_hz=float(cfg.data.filter_for_embedding_hz),
        batch_size=int(cfg.train.batch_size),
        device=device,
    )

    results = evaluate_retrieval(
        recons,
        durations_s=list(cfg.eval.durations_s),
        top_k=int(cfg.eval.top_k),
        max_segments=int(cfg.eval.identification_n_segments),
    )

    out_path = Path(args.output) if args.output else Path(cfg.paths.log_dir) / "retrieval_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump([asdict(r) for r in results], f, indent=2)
    log.info(f"Wrote results to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
