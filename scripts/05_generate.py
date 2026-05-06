#!/usr/bin/env python
"""Generate text via beam search from MEG.

Usage:
    python scripts/05_generate.py --config configs/default.yaml \
        --checkpoint checkpoints/best.pt --output outputs/decoded.json
"""
from __future__ import annotations

import sys
from pathlib import Path

import h5py
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from meg2text.data.dataset import discover_trials, split_trials
from meg2text.data.preprocess import resolve_subjects
from meg2text.evaluation.beam_search import (
    beam_search_decode, build_decoder_vocab, write_outputs,
)
from meg2text.evaluation.retrieval import reconstruct_test_trials
from meg2text.models.cwer import CWEREncoder
from meg2text.utils.config import parse_args_and_load_config
from meg2text.utils.logging import setup_logging, banner
from meg2text.utils.seed import set_seed


def main() -> int:
    cfg, args = parse_args_and_load_config(extra_args=[
        ("--checkpoint", dict(type=str, required=True)),
        ("--output",     dict(type=str, default=None)),
    ])
    log = setup_logging(cfg.paths.log_dir, run_name="generate")
    print(banner("05 · Beam-search text generation"))
    set_seed(int(cfg.train.seed))

    # Load LM for both embedding extraction and prior
    from transformers import AutoModelForCausalLM, AutoTokenizer
    device = "cuda" if torch.cuda.is_available() else "cpu"
    log.info(f"Loading LM '{cfg.embedding.model_name}' on {device}")
    tokenizer = AutoTokenizer.from_pretrained(cfg.embedding.model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    lm = AutoModelForCausalLM.from_pretrained(cfg.embedding.model_name).to(device)
    lm.eval()

    # Load CWER
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    state = ckpt["model_state"]
    in_channels = state["spatial.weight"].shape[1]
    n_subjects = (state["subject_layer.weight"].shape[0]
                  if "subject_layer.weight" in state else 1)

    cwer = CWEREncoder(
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
    cwer.load_state_dict(state)
    cwer.eval()

    # Pull test trials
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

    # Reconstruct embeddings for each test trial
    recons = reconstruct_test_trials(
        model=cwer,
        test_trials=test_trials,
        subject_to_idx=subject_to_idx,
        segment_seconds=float(cfg.data.segment_seconds),
        stim_response_lag_s=float(cfg.data.stim_response_lag_s),
        embedding_lowpass_hz=float(cfg.data.filter_for_embedding_hz),
        batch_size=int(cfg.train.batch_size),
        device=device,
    )

    # Build decoder vocabulary from training stories
    log.info("Building decoder vocabulary...")
    decoder_vocab = build_decoder_vocab(cfg.paths.emb_cache, min_count=2)
    log.info(f"Decoder vocab size: {len(decoder_vocab)}")

    # Decode each test trial
    predictions: dict[str, str] = {}
    for trial in test_trials:
        with h5py.File(trial.emb_path, "r") as f:
            onsets = f["onsets_s"][:]
            offsets = f["offsets_s"][:]
        rec = recons[trial.trial_id]
        text = beam_search_decode(
            pred_full=rec["pred"],
            sample_rate=float(rec["sample_rate"]),
            word_onsets_s=onsets,
            word_offsets_s=offsets,
            lm=lm,
            tokenizer=tokenizer,
            layer_index=int(cfg.embedding.layer_index),
            pooling=str(cfg.embedding.pooling),
            decoder_vocab=decoder_vocab,
            beam_width=int(cfg.generation.beam_width),
            nucleus_p=float(cfg.generation.nucleus_p),
            nucleus_r=float(cfg.generation.nucleus_r),
            context_words=int(cfg.generation.context_words),
            device=device,
            scoring=str(cfg.generation.scoring),
        )
        predictions[trial.trial_id] = text
        log.info(f"[{trial.trial_id}] {text[:200]}{'...' if len(text) > 200 else ''}")

    out_path = args.output or cfg.generation.output_path
    write_outputs(predictions, out_path)
    log.info(f"Wrote decoded text to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
