#!/usr/bin/env python
"""Preprocess raw MEG-MASC BIDS data into per-trial caches.

Usage:
    python scripts/01_preprocess.py --config configs/default.yaml
    python scripts/01_preprocess.py --config configs/small.yaml
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from meg2text.data.preprocess import run_preprocessing
from meg2text.utils.config import parse_args_and_load_config, save_config
from meg2text.utils.logging import setup_logging, banner


def main() -> int:
    cfg, _ = parse_args_and_load_config()
    log = setup_logging(cfg.paths.log_dir, run_name="preprocess")
    print(banner("01 · MEG preprocessing"))
    log.info(f"Config: {cfg}")

    run_preprocessing(cfg)
    save_config(cfg, Path(cfg.paths.cache_dir) / "preprocess_config.yaml")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
