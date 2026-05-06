# meg2text

A personal-interest replication of [Tang et al. (2023), *Semantic reconstruction of continuous language from non-invasive brain recordings*](https://www.nature.com/articles/s41593-023-01304-9), adapted from fMRI to MEG and run on the open [MEG-MASC](https://www.nature.com/articles/s41597-023-02752-5) dataset.

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Status: pre-training](https://img.shields.io/badge/status-pre--training-orange.svg)](#current-status)

---

## What this is

A reimplementation, written end-to-end in PyTorch, of the language-decoding framework from Tang, LeBel, Jain, & Huth (2023, *Nat Neurosci* 26, 858–866). Their original work used **fMRI** to decode continuous language from brain activity. This repo adapts the same overall pipeline to **MEG** — much higher temporal resolution, much lower spatial resolution, and (because MEG-MASC is open) reproducible by anyone with the dataset.

The architectural choices, beyond the fMRI→MEG adaptation, draw heavily on:

- **Wang et al. (2024)** *Semantic Reconstruction of Continuous Language from MEG Signals* (ICASSP) — for the contrastive MEG-encoder setup
- **Défossez et al. (2023)** *Decoding speech perception from non-invasive brain recordings* (Nat Mach Intell) — for the multi-subject conditioning layer

I did some of this at google colab at high school and ran 3 subjects during my intern at ECNU, unfortunately the computer that I stored my results are no longer available to me. I am building my profile recently and decided to wrap up previous works and push them here  **This was a learning project, not a research lab output.** I built it because I wanted to actually understand the Tang et al. pipeline by writing it from scratch, and because no public MEG-to-text replication on MEG-MASC currently exists.

## What it isn't

**Trained yet.** The code is structurally complete and passes a smoke-test suite, but I don't currently have the GPU access to run the full 27-subject training. The repo is published in case (a) someone finds the code useful as a reference implementation, or (b) someone with spare GPU time wants to actually run it. See [Current status](#current-status) below for honest details about what's verified and what isn't.

---

## How it works

### Overall pipeline

The Tang et al. framework, ported to MEG:

```
raw MEG-MASC (BIDS)
        │
        ▼
[01] preprocessing      ──  band-pass + notch + (optional) ICA, downsample to 120 Hz,
                            parse word events from BIDS .tsv, cache to .npz/.parquet
        │
        ▼
[02] LM embedding       ──  GPT-2 layer-8 hidden states for each word, with 32-token
                            left context, cached to .h5
                            (Tang et al. used GPT-1; modernised here)
        │
        ▼
[03] CWER training      ──  multi-subject contrastive encoder (dilated conv +
                            per-subject linear layer) aligned to GPT-2 embeddings
                            via InfoNCE with Pearson similarity; AMP, accelerate,
                            checkpointing, optional W&B
        │
        ▼
[04] retrieval eval     ──  top-K and rank accuracy at 3, 5, and 10 second segment
                            durations (Wang Table 1 style)
        │
        ▼
[05] text generation    ──  beam search with autoregressive LM prior, scored by
                            similarity to reconstructed embeddings (Tang/Wang Stage 2)
```

### The encoder (`CWEREncoder`)

Maps a MEG segment `[B, C, T]` to a continuous word-embedding sequence `[B, D, T]`:

```
MEG [B, C=208, T=480 (4s @ 120Hz)]
  │
  ├── 1×1 spatial conv     →  hidden_dim
  ├── per-subject layer    (S × C × C, identity-initialised; from Défossez 2023)
  ├── 5× dilated conv blocks  (kernel 3, dilation 1,2,4,8,16, GLU + BN + GELU)
  ├── 1×1 conv head        →  embedding_dim (768 for GPT-2)
  ▼
Predicted Ẑ [B, 768, T]
        │
        ▼
   InfoNCE vs. true Z, with cross-batch negative buffer
```

Both backbones are supported (`model.backbone: dilated_conv | transformer`) for ablations. Subject layer can be toggled (`model.use_subject_layer`) to reproduce the key finding from Wang et al.

### Why each design choice

| Decision | Why | Source |
|---|---|---|
| Bayesian-ish "encoder + LM prior + beam search" | Solves the ill-posed inverse problem when there are far more words than brain samples | Tang et al. 2023, framework |
| Dilated conv backbone (default) | Works on small MEG datasets; Transformer overfits without 100+ hours of MEG | Wang 2024, Défossez 2023 |
| Per-subject linear layer | Largest single ablation gain — separates subject-shared vs subject-specific structure | Wang 2024 Table 1, Défossez 2023 |
| InfoNCE with Pearson similarity | More stable than MSE on noisy regression targets | Wang 2024, eq. 1 |
| GPT-2 layer 8 as embedding target | Middle layers of LMs correlate best with brain responses | Toneva & Wehbe, NeurIPS 2019 |
| Open-vocabulary beam search (Stage 5) | Closed-set classification is too limited for a real BCI; this is the part that makes the project ambitious | Tang et al. 2023 |

### How this differs from the original Tang et al.

| | Tang et al. 2023 | this repo |
|---|---|---|
| Modality | fMRI (BOLD signal, ~10 s response) | MEG (~ms-resolved magnetic fields) |
| Subjects | 3, 16 hours each, private dataset | 27, ~2 hours each, MEG-MASC (public) |
| Encoding direction | Predict brain activity from candidate text, score by likelihood | Predict text embedding from brain activity, score by Pearson |
| Encoder | Linearised FIR over semantic features | Multi-subject contrastive deep net |
| Language model | GPT-1 (custom-trained) | GPT-2 (off-the-shelf, fine-tunable) |

The MEG variant trades the spatial resolution Tang et al. relied on for ~2,000× better temporal resolution, which is why a contrastive-encoder formulation makes more sense than their generative-encoding approach.

---

## Current status

### What's verified (smoke tests passing)

- ✅ Forward shapes for both backbones (`dilated_conv`, `transformer`)
- ✅ Subject layer is identity-initialised and numerically stable
- ✅ InfoNCE loss is lower for correct (predicted, target) pairs than random ones
- ✅ Continuous embedding carry-forward correctly fills inter-word gaps
- ✅ All imports + YAML configs resolve cleanly

### What hasn't been validated yet (because: no GPU)

- ❓ Real-data preprocessing on the full 27 subjects — tested only at the unit level, not on actual BIDS files
- ❓ Whether `_parse_word_events()` handles both `bids_anonym` and `bids_anonym2` event-table schemas (best-effort fallback included)
- ❓ Whether the chosen 150 ms stim-response lag is correct for MEG-MASC (Wang et al. used 250 ms on Donders)
- ❓ Whether the model converges on retrieval before validation loss plateaus

### If you want to run it

I'd be genuinely happy if someone with spare GPU time gives this a try. There's no formal collaboration ask — open an issue with whatever you find, and if it leads anywhere interesting, we can talk.

A 24 GB GPU (RTX 4090 / A6000 / A100) for ~24-36 hours is enough for the full run. Setup is below.

---

## Setup

```bash
git clone https://github.com/zhangjiashu0612/meg2text
cd meg2text
python -m venv .venv && source .venv/bin/activate
pip install -e .
```

### 1. Get MEG-MASC

The dataset lives on **OSF**, not OpenNeuro. ~70 GB total.

```bash
pip install osfclient
mkdir -p data/raw_osf
osf -p ag3kj clone data/raw_osf

# Merge the two BIDS parts into one root
mkdir -p data/bids_anonym
rsync -a data/raw_osf/osfstorage/bids_anonym/  data/bids_anonym/
rsync -a data/raw_osf/osfstorage/bids_anonym2/ data/bids_anonym/
```

After this, `data/bids_anonym/sub-01/` through `sub-27/` should exist.

OSF page (browser download): <https://osf.io/ag3kj/>

### 2. (Optional) GPT-2 is pulled automatically

HuggingFace `transformers` downloads `gpt2` (~500 MB) on first run of stage 02.

---

## Quick start

```bash
# Sanity-check the architecture (no data needed; CPU-only OK)
pytest tests/test_smoke.py -v

# Smoke test on 3 subjects (~2 hr on a single 24GB GPU)
python scripts/01_preprocess.py        --config configs/small.yaml
python scripts/02_extract_embeddings.py --config configs/small.yaml
python scripts/03_train.py             --config configs/small.yaml
python scripts/04_evaluate.py          --config configs/small.yaml \
                                       --checkpoint checkpoints/small/best.pt

# Full run (~24-36 hr on a single A6000/A100)
python scripts/01_preprocess.py        --config configs/default.yaml
python scripts/02_extract_embeddings.py --config configs/default.yaml
python scripts/03_train.py             --config configs/default.yaml
python scripts/04_evaluate.py          --config configs/default.yaml \
                                       --checkpoint checkpoints/best.pt
```

All hyperparameters live in `configs/*.yaml`; CLI overrides via OmegaConf-style dotted keys:

```bash
python scripts/03_train.py --config configs/default.yaml \
       train.batch_size=64 model.use_subject_layer=false
```

---

## Project layout

```
meg2text/
├── configs/
│   ├── default.yaml            full 27-subject training
│   └── small.yaml              3-subject smoke test
├── src/meg2text/
│   ├── data/
│   │   ├── preprocess.py       BIDS → cached .npz/.parquet
│   │   ├── embeddings.py       LM word-embedding extraction
│   │   └── dataset.py          PyTorch Dataset + train/val/test split
│   ├── models/
│   │   ├── blocks.py           DilatedConvBlock, SubjectLayer
│   │   ├── cwer.py             CWER encoder (dilated_conv | transformer)
│   │   └── losses.py           InfoNCE (Pearson similarity)
│   ├── training/trainer.py     accelerate-based loop, AMP, checkpointing
│   ├── evaluation/
│   │   ├── retrieval.py        segment-level top-K & rank accuracy
│   │   └── beam_search.py      Tang/Wang text generation
│   └── utils/                  config, logging, seed
├── scripts/                    01–05 entry points
└── tests/test_smoke.py         passes ✓
```

---

## Known gotchas

These are the most likely places things will break on real data — flagged in advance so future-me (or anyone running it) saves debugging time:

1. **Word-event parsing.** MEG-MASC's `events.tsv` schema may differ between part 1 and part 2 of the dataset. The parser tries `word`, `trial_type`, `value` in order with a regex filter. If you see "0 word events" in stage 01, print one example file's columns and adjust `_parse_word_events()` in `src/meg2text/data/preprocess.py`.

2. **ICA without EOG.** MEG-MASC has no EOG channel; the code falls back gracefully to no rejection. For serious runs, either use `mne.preprocessing.create_eog_epochs` with a frontal MEG proxy, or set `data.apply_ica: false` (the band-pass filter does most of the work for low-frequency semantic decoding anyway).

3. **Beam search is slow.** Stage 5 is the bottleneck. Run Stage 4 retrieval first; if rank accuracy < 70%, the encoder probably hasn't learned enough to make text generation worthwhile.

4. **`bids_anonym2` may need separate session indexing.** The default config assumes `sessions: [0, 1]`; verify actual session numbers after merging.

---

## Citation

If this code is useful in your work, please cite the original papers — they are the actual research contribution. This repo is just an implementation:

```bibtex
@article{tang2023semantic,
  title   = {Semantic reconstruction of continuous language from non-invasive brain recordings},
  author  = {Tang, Jerry and LeBel, Amanda and Jain, Shailee and Huth, Alexander G},
  journal = {Nature Neuroscience},
  volume  = {26},
  number  = {5},
  pages   = {858--866},
  year    = {2023},
  doi     = {10.1038/s41593-023-01304-9}
}

@inproceedings{wang2024semantic,
  title     = {Semantic Reconstruction of Continuous Language from {MEG} Signals},
  author    = {Wang, Bo and Xu, Xiran and Zhang, Longxiang and Xiao, Boda
               and Wu, Xihong and Chen, Jing},
  booktitle = {ICASSP 2024},
  year      = {2024}
}

@article{defossez2023decoding,
  title   = {Decoding speech perception from non-invasive brain recordings},
  author  = {D{\'e}fossez, Alexandre and Caucheteux, Charlotte and Rapin, J{\'e}r{\'e}my
             and Kabeli, Ori and King, Jean-R{\'e}mi},
  journal = {Nature Machine Intelligence},
  volume  = {5},
  pages   = {1097--1103},
  year    = {2023}
}

@article{gwilliams2023megmasc,
  title   = {Introducing {MEG-MASC}: a high-quality magneto-encephalography dataset
             for evaluating natural speech processing},
  author  = {Gwilliams, Laura and Flick, Graham and Marantz, Alec
             and Pylkk{\"a}nen, Liina and Poeppel, David and King, Jean-R{\'e}mi},
  journal = {Scientific Data},
  volume  = {10},
  pages   = {862},
  year    = {2023}
}
```

The code in this repo is MIT-licensed (see [LICENSE](LICENSE)). The papers above are the intellectual content — please cite them.

---

## License

Code: MIT.
Dataset (MEG-MASC): see the [original release](https://osf.io/ag3kj/) for terms.
Pre-trained models (GPT-2): MIT (OpenAI's model license).

---

## Contact

- **Issues / questions:** GitHub issues (visible to others, easier to discover)
- **Direct:** zhangjiashu0612@gmail.com

This is a personal project. I'll respond when I can, but I'm an undergrad with an unpredictable schedule — please don't take a slow reply personally.
