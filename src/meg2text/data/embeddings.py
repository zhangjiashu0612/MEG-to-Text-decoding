"""Extract contextual word embeddings from a pre-trained LM.

For every word w_i appearing in any cached events.parquet, we form the context
    (w_{i-K+1}, ..., w_{i-1}, w_i)
feed it through the LM, and take the hidden state at `layer_index` for the last
token of w_i.  Each subject × session × task is processed independently, but
many tasks share words, so we cache by (task, session)-aware word position to
preserve full context.

Outputs (HDF5):
    cache/embeddings/sub-XX_ses-Y_task-Z.h5
        - embeddings : float32 (n_words, embedding_dim)
        - words      : utf-8 strings (n_words,)
        - onsets_s   : float64 (n_words,)
        - offsets_s  : float64 (n_words,)
"""
from __future__ import annotations

import logging
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

log = logging.getLogger(__name__)


def extract_for_trial(
    events_parquet: Path,
    out_h5: Path,
    *,
    model,
    tokenizer,
    layer_index: int,
    context_words: int,
    pooling: str,
    device: str,
    batch_size: int,
    overwrite: bool = False,
) -> Path | None:
    if out_h5.exists() and not overwrite:
        return out_h5

    df = pd.read_parquet(events_parquet)
    if len(df) == 0:
        log.warning(f"No words in {events_parquet}; skipping.")
        return None

    words = df["word"].astype(str).tolist()
    onsets = df["onset"].astype(float).to_numpy()
    durations = df["duration"].astype(float).to_numpy()
    offsets = onsets + durations

    # Build context strings for each word
    contexts: list[str] = []
    for i in range(len(words)):
        lo = max(0, i - context_words + 1)
        contexts.append(" ".join(words[lo:i + 1]))

    # Determine target token offset within each context (last token of last word)
    embed_dim = model.config.hidden_size
    n = len(contexts)
    out = np.zeros((n, embed_dim), dtype=np.float32)

    model.eval()
    with torch.no_grad():
        for start in range(0, n, batch_size):
            end = min(n, start + batch_size)
            batch_texts = contexts[start:end]
            enc = tokenizer(
                batch_texts,
                padding=True,
                return_tensors="pt",
                truncation=True,
                max_length=2048,
            ).to(device)

            outputs = model(
                input_ids=enc["input_ids"],
                attention_mask=enc["attention_mask"],
                output_hidden_states=True,
            )
            hidden = outputs.hidden_states[layer_index]  # (B, T, D)

            # Pool to a single vector per item
            if pooling == "last_token":
                # Use the last *non-pad* token's hidden state
                lengths = enc["attention_mask"].sum(dim=1) - 1   # (B,)
                idx = lengths.view(-1, 1, 1).expand(-1, 1, hidden.size(-1))
                pooled = hidden.gather(1, idx).squeeze(1)        # (B, D)
            elif pooling == "mean":
                mask = enc["attention_mask"].unsqueeze(-1).float()
                pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
            else:
                raise ValueError(f"Unknown pooling: {pooling}")

            out[start:end] = pooled.float().cpu().numpy()

    out_h5.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(out_h5, "w") as f:
        f.create_dataset("embeddings", data=out, compression="gzip")
        f.create_dataset(
            "words",
            data=np.asarray(words, dtype=h5py.string_dtype(encoding="utf-8")),
        )
        f.create_dataset("onsets_s", data=onsets.astype(np.float64))
        f.create_dataset("offsets_s", data=offsets.astype(np.float64))
        f.attrs["embedding_dim"] = embed_dim
        f.attrs["layer_index"] = layer_index
        f.attrs["pooling"] = pooling

    return out_h5


def run_extraction(cfg) -> None:
    from transformers import AutoModel, AutoTokenizer

    emb_cfg = cfg.embedding
    paths = cfg.paths

    device = emb_cfg.device if torch.cuda.is_available() and emb_cfg.device == "cuda" else "cpu"
    log.info(f"Loading LM '{emb_cfg.model_name}' for embedding extraction (device={device})")

    tokenizer = AutoTokenizer.from_pretrained(emb_cfg.model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModel.from_pretrained(emb_cfg.model_name).to(device)
    model.eval()

    meg_cache = Path(paths.meg_cache)
    out_root = Path(paths.emb_cache)

    # Iterate every events.parquet in the cache
    parquets = sorted(meg_cache.rglob("*_events.parquet"))
    if not parquets:
        raise FileNotFoundError(
            f"No events.parquet files under {meg_cache}. Run 01_preprocess.py first."
        )

    log.info(f"Extracting embeddings for {len(parquets)} recordings.")
    for ep in tqdm(parquets, desc="Embeddings"):
        # Mirror folder structure under emb_cache
        rel = ep.relative_to(meg_cache).with_suffix(".h5")
        rel = rel.with_name(rel.name.replace("_events.h5", ".h5"))
        out_h5 = out_root / rel
        try:
            extract_for_trial(
                events_parquet=ep,
                out_h5=out_h5,
                model=model,
                tokenizer=tokenizer,
                layer_index=int(emb_cfg.layer_index),
                context_words=int(emb_cfg.context_words),
                pooling=str(emb_cfg.pooling),
                device=device,
                batch_size=int(emb_cfg.batch_size),
            )
        except Exception as e:  # noqa: BLE001
            log.error(f"Failed embedding extraction for {ep}: {e}")
