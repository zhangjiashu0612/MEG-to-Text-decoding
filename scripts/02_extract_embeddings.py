#!/usr/bin/env python
"""Extract LM word embeddings for all cached events.

Usage:
    python scripts/02_extract_embeddings.py --config configs/default.yaml
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from meg2text.data.embeddings import run_extraction
from meg2text.utils.config import parse_args_and_load_config
from meg2text.utils.logging import setup_logging, banner


def main() -> int:
    cfg, _ = parse_args_and_load_config()
    log = setup_logging(cfg.paths.log_dir, run_name="embeddings")
    print(banner("02 · LM embedding extraction"))
    log.info(f"Embedding model: {cfg.embedding.model_name}, "
             f"layer={cfg.embedding.layer_index}, ctx={cfg.embedding.context_words}")

    run_extraction(cfg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
