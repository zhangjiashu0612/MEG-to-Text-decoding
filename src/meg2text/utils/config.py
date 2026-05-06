"""Config loading + CLI override merging via OmegaConf."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

from omegaconf import DictConfig, OmegaConf


def load_config(path: str | Path, cli_overrides: list[str] | None = None) -> DictConfig:
    """Load a YAML config and apply dotted-key overrides from the CLI.

    Examples
    --------
    >>> cfg = load_config("configs/default.yaml", ["train.batch_size=64"])
    >>> cfg.train.batch_size
    64
    """
    base = OmegaConf.load(str(path))
    if cli_overrides:
        cli = OmegaConf.from_dotlist(cli_overrides)
        base = OmegaConf.merge(base, cli)
    return base  # type: ignore[return-value]


def parse_args_and_load_config(extra_args: list[tuple[str, dict[str, Any]]] | None = None,
                                ) -> tuple[DictConfig, argparse.Namespace]:
    """Standard CLI: --config PATH [overrides ...] [extra named args ...]

    Anything that contains a "=" is treated as an OmegaConf override; all other
    leftover args are passed to argparse using the schema in `extra_args`.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    if extra_args:
        for name, kwargs in extra_args:
            parser.add_argument(name, **kwargs)

    # Split argv into known + override tokens
    known, leftover = parser.parse_known_args()
    overrides = [tok for tok in leftover if "=" in tok]
    unknown = [tok for tok in leftover if "=" not in tok]
    if unknown:
        print(f"[config] Ignoring unknown args: {unknown}", file=sys.stderr)

    cfg = load_config(known.config, overrides)
    return cfg, known


def save_config(cfg: DictConfig, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        OmegaConf.save(cfg, f)
