# meg2text — MEG-to-Text Decoding on MEG-MASC

A research codebase for decoding continuous language from MEG signals, inspired
by Wang et al. (ICASSP 2024) *Semantic Reconstruction of Continuous Language from
MEG Signals* and Tang et al. (Nat Neurosci 2023) *Semantic reconstruction of
continuous language from non-invasive brain recordings*. Targets the MEG-MASC
dataset (Gwilliams et al., Sci Data 2023).

## Pipeline overview

```
     ┌──────────────┐   ┌──────────────┐   ┌──────────────┐
     │  raw BIDS    │──▶│ preprocess   │──▶│  cache       │
     │  MEG + .tsv  │   │ (filter/ICA) │   │  (.npz)      │
     └──────────────┘   └──────────────┘   └──────┬───────┘
                                                  │
     ┌──────────────┐   ┌──────────────┐          │
     │ story texts  │──▶│ LM embedding │──────┐   │
     └──────────────┘   │ extraction   │      │   │
                        └──────────────┘      ▼   ▼
                                        ┌──────────────────┐
                                        │ CWER training    │
                                        │ (InfoNCE loss)   │
                                        └────────┬─────────┘
                                                 │
                                  ┌──────────────┴──────────────┐
                                  ▼                             ▼
                       ┌─────────────────┐         ┌────────────────────┐
                       │ segment-level   │         │ beam-search text   │
                       │ retrieval eval  │         │ generation (opt.)  │
                       └─────────────────┘         └────────────────────┘
```

## What you (the human) need to download

### 1. MEG-MASC dataset (~70 GB)

The dataset lives on **OSF**, not OpenNeuro. Download both parts and merge:

- Project page: <https://osf.io/ag3kj/>
- Files to download:
  - `bids_anonym` (MEG-MASC part 1)
  - `bids_anonym2` (MEG-MASC part 2 / "MEG-MASC 2")
- Reference repo (use `osf` CLI or the web UI): <https://github.com/kingjr/meg-masc>

Easiest download with `osf` CLI:

```bash
pip install osfclient
osf -p ag3kj clone data/raw_osf      # downloads everything to data/raw_osf/
```

Then **merge** the two part directories into a single BIDS root:

```bash
mkdir -p data/bids_anonym
rsync -a data/raw_osf/osfstorage/bids_anonym/  data/bids_anonym/
rsync -a data/raw_osf/osfstorage/bids_anonym2/ data/bids_anonym/   # may overwrite participants.tsv; that's fine
```

After this you should have `data/bids_anonym/sub-01/ ... sub-27/` plus
top-level BIDS files (`participants.tsv`, `dataset_description.json`, etc.).

### 2. Language model (auto-downloaded)

The LM used for word embeddings and (optional) beam search is pulled
automatically by HuggingFace Transformers on first run.
Default: `gpt2` (small, ~500 MB). Can be swapped via config.

### 3. (Optional) BERT for evaluation

`bert-base-uncased` is auto-downloaded for `BERTScore` evaluation when
generating text.

## Final folder layout (after download)

```
meg2text/
├── configs/
├── data/
│   ├── bids_anonym/                 ← raw MEG-MASC (you place this here)
│   │   ├── sub-01/
│   │   ├── ...
│   │   └── sub-27/
│   ├── cache/                       ← created by preprocessing
│   │   ├── meg/sub-01/...
│   │   └── embeddings/...
│   └── splits/                      ← created by training
├── src/meg2text/
├── scripts/
└── checkpoints/                     ← created by training
```

## Quick start (for Claude Code or human)

```bash
# 0. Environment
python -m venv .venv && source .venv/bin/activate
pip install -e .                     # installs package + deps from pyproject.toml
# Or: pip install -r requirements.txt

# 1. Preprocess MEG (slow; ~1-2 hr on full dataset, parallelize over subjects)
python scripts/01_preprocess.py --config configs/default.yaml

# 2. Extract LM embeddings for all words in the stimuli (~10 min)
python scripts/02_extract_embeddings.py --config configs/default.yaml

# 3. Train CWER encoder (~6-24 hr depending on hardware; can resume)
python scripts/03_train.py --config configs/default.yaml

# 4. Evaluate (segment-level retrieval — Wang Table 1 style)
python scripts/04_evaluate.py --config configs/default.yaml \
       --checkpoint checkpoints/best.pt

# 5. (Optional) Beam-search text generation
python scripts/05_generate.py --config configs/default.yaml \
       --checkpoint checkpoints/best.pt --output outputs/decoded.json
```

To run a fast sanity check on a single subject:

```bash
python scripts/03_train.py --config configs/small.yaml
```

## Configuration

All hyperparameters live in YAML under `configs/`. Override any field via the
CLI (uses OmegaConf-style dotted keys):

```bash
python scripts/03_train.py --config configs/default.yaml \
    train.batch_size=64 model.hidden_dim=320
```

Two configs are provided:

- `configs/default.yaml` — full 27-subject training, intended for serious runs
- `configs/small.yaml` — 3 subjects, short epochs, for smoke-testing

## Architecture summary

CWER (Continuous Word Embedding Reconstruction) encoder:

```
MEG [B, C, T]                       (C ≈ 208, T ≈ 480 for 4s @ 120Hz)
  │
  ├── 1×1 spatial conv  →  hidden_dim
  ├── per-subject linear (subject layer)
  ├── 5× residual dilated conv blocks  (kernel 3, dilation 1,2,4,8,16)
  ├── 1×1 conv  →  embedding_dim
  ▼
Predicted Ẑ [B, D, T]                (D = LM hidden size, e.g. 768)
                                          │
                                          ▼
                                   InfoNCE loss vs. true Z
                                   (contrastive over batch + neg samples)
```

The CWER backbone is selectable via `model.backbone` in YAML:
- `dilated_conv` (default; Wang-style, fast, robust)
- `transformer` (channel-attention frontend + temporal Transformer; more parameters)

## Citing

If this codebase is useful, cite the underlying papers:

- Wang et al., *Semantic Reconstruction of Continuous Language from MEG Signals.* ICASSP 2024.
- Tang et al., *Semantic reconstruction of continuous language from non-invasive brain recordings.* Nat Neurosci 2023.
- Gwilliams et al., *Introducing MEG-MASC.* Sci Data 2023.
- Défossez et al., *Decoding speech perception from non-invasive brain recordings.* Nat Mach Intell 2023.

License: MIT.
