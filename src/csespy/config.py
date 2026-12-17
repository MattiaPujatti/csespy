"""Run configuration: frozen dataclasses loaded from a YAML file."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import yaml

ENV_VAR = "CSESPY_CONFIG"
DEFAULT_FILE = Path("config.yaml")


@dataclass(frozen=True)
class Paths:
    raw: Path
    clean: Path
    cache: Path
    logs: Path


@dataclass(frozen=True)
class ZarrSettings:
    codec: str = "zstd"
    clevel: int = 9
    chunk_rows: int = 1024
    shard_rows: int = 65536
    aggregate: bool = True


@dataclass(frozen=True)
class Config:
    paths: Paths
    zarr: ZarrSettings = field(default_factory=ZarrSettings)
    log_level: str = "INFO"


def _resolve(base: Path, value: str) -> Path:
    p = Path(value).expanduser()
    return p if p.is_absolute() else (base / p).resolve()


def load_config(path: Path | str | None = None) -> Config:
    """Load the config: explicit path > $CSESPY_CONFIG > ./config.yaml."""
    path = Path(path or os.environ.get(ENV_VAR) or DEFAULT_FILE).resolve()
    with path.open() as f:
        raw = yaml.safe_load(f) or {}

    base = path.parent
    paths = Paths(**{k: _resolve(base, v) for k, v in raw["paths"].items()})
    zarr = ZarrSettings(**raw.get("zarr", {}))
    return Config(paths=paths, zarr=zarr, log_level=raw.get("log_level", "INFO"))
