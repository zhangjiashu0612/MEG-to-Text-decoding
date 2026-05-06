"""Project logging — rich console + rotating file log."""
from __future__ import annotations

import logging
import sys
from pathlib import Path

from rich.logging import RichHandler


def setup_logging(log_dir: str | Path | None = None,
                   level: str = "INFO",
                   run_name: str = "run") -> logging.Logger:
    log_format = "%(message)s"  # rich handles the rest
    handlers: list[logging.Handler] = [
        RichHandler(rich_tracebacks=True, markup=True, show_time=True, show_path=False)
    ]
    if log_dir is not None:
        log_dir = Path(log_dir)
        log_dir.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_dir / f"{run_name}.log")
        file_handler.setFormatter(
            logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s"))
        handlers.append(file_handler)

    logging.basicConfig(
        level=level,
        format=log_format,
        datefmt="[%X]",
        handlers=handlers,
        force=True,
    )

    log = logging.getLogger("meg2text")
    log.info(f"Logging initialised. log_dir={log_dir}")
    return log


def banner(msg: str, char: str = "=", width: int = 80) -> str:
    return f"\n{char*width}\n{msg.center(width)}\n{char*width}"
