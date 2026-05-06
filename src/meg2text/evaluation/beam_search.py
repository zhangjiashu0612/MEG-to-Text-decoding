"""Beam-search text generation from reconstructed embeddings.

Pipeline (per test trial):
  1. Use the trained CWER model to reconstruct Ẑ for the full trial.
  2. Run beam search:
        for each candidate sequence in the beam:
          - LM proposes next-word distribution given last K decoded words
          - Nucleus sampling → keep top-p, top-r%
          - For each continuation, get its embedding e from the LM
          - Score e against Ẑ in the (next word's) time slot via Pearson
        Keep top-k continuations across all candidates.
  3. Output the highest-scoring final candidate.

For the demo, we use the *true* word onsets (Wang/Tang both do this; predicting
word onsets from MEG is a separate, future model).
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path

import h5py
import numpy as np
import torch
from tqdm.auto import tqdm

log = logging.getLogger(__name__)


@dataclass
class BeamCandidate:
    words: list[str] = field(default_factory=list)
    score: float = 0.0


@torch.no_grad()
def beam_search_decode(
    pred_full: np.ndarray,            # (D, T) reconstructed embeddings
    sample_rate: float,
    word_onsets_s: np.ndarray,
    word_offsets_s: np.ndarray,
    *,
    lm,
    tokenizer,
    layer_index: int,
    pooling: str,
    decoder_vocab: list[str],
    beam_width: int = 200,
    nucleus_p: float = 0.9,
    nucleus_r: float = 0.1,
    context_words: int = 32,
    device: str = "cuda",
    scoring: str = "pearson",
) -> str:
    """Run beam-search decoding and return the best decoded sentence."""
    n_words = len(word_onsets_s)
    if n_words == 0:
        return ""

    # Pre-tokenize decoder vocabulary
    vocab_set = set(decoder_vocab)

    beam: list[BeamCandidate] = [BeamCandidate(words=[], score=0.0)]

    for w_i in tqdm(range(n_words), desc="Beam search", leave=False):
        # Time slot of word i in pred_full
        s = max(0, int(round(word_onsets_s[w_i] * sample_rate)))
        e = max(s + 1, int(round(word_offsets_s[w_i] * sample_rate)))
        e = min(e, pred_full.shape[1])
        if e <= s:
            continue
        z_hat = pred_full[:, s:e].mean(axis=1)        # (D,)
        z_hat = _normalize(z_hat)

        new_beam: list[BeamCandidate] = []

        # For each candidate, propose next-word continuations
        for cand in beam:
            ctx = " ".join(cand.words[-context_words:])
            input_ids = tokenizer.encode(ctx if ctx else tokenizer.bos_token or " ",
                                          return_tensors="pt").to(device)
            outputs = lm(input_ids)
            logits = outputs.logits[0, -1, :]                         # (V,)
            probs = torch.softmax(logits, dim=-1)

            # Nucleus filter
            sorted_p, sorted_i = torch.sort(probs, descending=True)
            cum = torch.cumsum(sorted_p, dim=0)
            keep = cum <= nucleus_p
            keep[0] = True
            sorted_p = sorted_p[keep]; sorted_i = sorted_i[keep]
            top_p = sorted_p[0]
            keep_r = sorted_p >= nucleus_r * top_p
            sorted_p = sorted_p[keep_r]; sorted_i = sorted_i[keep_r]

            # Decode candidates' first token to a word string and only keep those
            # whose top-token decodes to something in our decoder vocabulary.
            tok_ids = sorted_i.tolist()
            for tid in tok_ids[: min(50, len(tok_ids))]:   # cap candidates per beam
                # Decode "<ctx> <new_token>"; extract the suffix as candidate word
                proposed_full = tokenizer.decode(input_ids[0].tolist() + [tid]).strip()
                old_full = tokenizer.decode(input_ids[0].tolist()).strip()
                new_word = proposed_full[len(old_full):].strip().split()
                if not new_word:
                    continue
                w = new_word[0].lower()
                if w not in vocab_set:
                    continue
                # Embed candidate word in context
                cand_text = (ctx + " " + w).strip()
                e_cand = _embed_last_word(
                    lm, tokenizer, cand_text,
                    layer_index=layer_index, pooling=pooling, device=device,
                )                                              # (D,)
                e_cand = _normalize(e_cand.cpu().numpy())
                if scoring == "pearson":
                    sim = float(np.dot(z_hat, e_cand))
                elif scoring == "cosine":
                    sim = float(np.dot(z_hat, e_cand))
                else:
                    raise ValueError(scoring)
                new_beam.append(BeamCandidate(
                    words=cand.words + [w],
                    score=cand.score + sim,
                ))

        # Prune to beam_width
        new_beam.sort(key=lambda c: -c.score)
        beam = new_beam[:beam_width]
        if not beam:
            beam = [BeamCandidate(words=[], score=0.0)]

    return " ".join(beam[0].words) if beam else ""


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #

@torch.no_grad()
def _embed_last_word(lm, tokenizer, text: str, *, layer_index: int, pooling: str, device: str
                     ) -> torch.Tensor:
    enc = tokenizer(text, return_tensors="pt", truncation=True, max_length=2048).to(device)
    out = lm(**enc, output_hidden_states=True)
    hidden = out.hidden_states[layer_index]              # (1, T, D)
    if pooling == "last_token":
        last = enc["attention_mask"].sum(dim=1) - 1
        return hidden[0, last.item(), :]
    elif pooling == "mean":
        return hidden[0].mean(dim=0)
    raise ValueError(pooling)


def _normalize(v: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    v = v - v.mean()
    n = np.linalg.norm(v) + eps
    return v / n


def build_decoder_vocab(emb_cache: str | Path, min_count: int = 2) -> list[str]:
    """Vocabulary = words that occur at least `min_count` times across all
    cached training embeddings."""
    counts: dict[str, int] = {}
    for h5 in Path(emb_cache).rglob("*.h5"):
        with h5py.File(h5, "r") as f:
            words = [w.decode("utf-8") if isinstance(w, bytes) else str(w)
                     for w in f["words"][:]]
        for w in words:
            counts[w.lower()] = counts.get(w.lower(), 0) + 1
    return sorted([w for w, c in counts.items() if c >= min_count])


def write_outputs(predictions: dict[str, str], out_path: str | Path) -> None:
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(predictions, f, indent=2, ensure_ascii=False)
