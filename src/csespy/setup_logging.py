"""Loguru setup."""


import sys
from datetime import datetime
from pathlib import Path

from loguru import logger

FMT = (
    "<green>{time:HH:mm:ss}</green> | "
    "<cyan>{process:08d}</cyan> | "
    "<level>{level: <8}</level> | "
    "<blue>{name}</blue>:<blue>{function}</blue>:<blue>{line}</blue> | "
    "<level>{message}</level>"  # loguru appends "\n{exception}" itself
)


def setup_logging(task: str, log_dir: Path, level: str = "INFO") -> Path:
    """Log to stderr (level) and to log_dir/<task>_<timestamp>.log (DEBUG)."""
    log_dir.mkdir(parents=True, exist_ok=True)
    logfile = log_dir / f"{task}_{datetime.now():%Y%m%d_%H%M%S}.log"

    common = dict(format=FMT, backtrace=False, diagnose=False, enqueue=True)
    logger.remove()
    logger.add(sys.stderr, level=level, colorize=True, **common)
    logger.add(logfile, level="DEBUG", colorize=False, **common)
    logger.enable("csespy")
    return logfile
