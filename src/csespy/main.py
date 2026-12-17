"""Example entry point: one CSES .h5 file -> one Zarr v3 store with shards.

    python main.py IN.h5 [OUT.zarr.zip] [--config config.yaml] [--level DEBUG]

OUT defaults to <paths.clean>/<IN stem>.zarr.zip.

Every variable keeps its h5 name, dtype, shape and attributes (lossless). It is cut into
chunks of zarr.chunk_rows rows along the first axis (whole extent along the others) and
compressed with Blosc (zarr.codec, zarr.clevel). Chunks are grouped in shards of up to
zarr.shard_rows rows: one object per shard instead of one per chunk, while single chunks
can still be read through the shard index.

Read back:
    import xarray as xr, zarr
    ds = xr.open_zarr(zarr.storage.ZipStore("OUT.zarr.zip", mode="r"))
"""

import argparse
import math
import os
import tempfile
import zipfile
from pathlib import Path

import h5py
import numpy as np
import zarr
from loguru import logger
from zarr.codecs import BloscCodec

from config import Config, load_config
from setup_logging import setup_logging

TASK = "compress"
TIME_VAR = "UTC_TIME"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Compress one CSES h5 file to a zarr v3 zip.")
    p.add_argument("src", type=Path, help="input .h5 file")
    p.add_argument("dst", type=Path, nargs="?", help="output .zarr.zip (default: in paths.clean)")
    p.add_argument("--config", help="YAML file (default: $CSESPY_CONFIG or ./config.yaml)")
    p.add_argument("--level", help="console log level (default: from config)")
    return p.parse_args()


def attrs_of(obj) -> dict:
    """h5 attributes -> JSON-friendly values."""
    def clean(v):
        if isinstance(v, bytes):
            return v.decode(errors="replace")
        if isinstance(v, np.ndarray):
            return [clean(x) for x in v.tolist()]
        if isinstance(v, np.generic):
            return v.item()
        return v
    return {k: clean(v) for k, v in obj.attrs.items()}


def dim_names(shape: tuple, n_time: int | None) -> list[str]:
    if not shape:
        return []
    first = "time" if shape[0] == n_time else f"n{shape[0]}"
    return [first] + [f"n{s}" for s in shape[1:]]


def chunking(shape: tuple, cfg: Config) -> tuple[tuple, tuple | None]:
    """(chunks, shards) along the first axis; scalars get one chunk and no shard."""
    if not shape:
        return (), None
    n = shape[0]
    rows = min(cfg.zarr.chunk_rows, max(n, 1))
    shard_rows = math.ceil(min(cfg.zarr.shard_rows, max(n, 1)) / rows) * rows  # multiple of rows
    return (rows, *shape[1:]), (shard_rows, *shape[1:])


def zip_store(store: Path, dst: Path) -> None:
    """Zip a directory store without extra compression (what zarr's ZipStore expects)."""
    with zipfile.ZipFile(dst, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as zf:
        for dirpath, _, files in os.walk(store):
            for fn in files:
                full = os.path.join(dirpath, fn)
                zf.write(full, os.path.relpath(full, store))


def convert(src: Path, dst: Path, cfg: Config) -> None:
    log = logger.bind(file=src.name)
    dst.parent.mkdir(parents=True, exist_ok=True)
    compressor = BloscCodec(cname=cfg.zarr.codec, clevel=cfg.zarr.clevel)

    # temp dir next to dst: /tmp may be too small for big files
    with h5py.File(src, "r") as f, tempfile.TemporaryDirectory(dir=dst.parent) as tmp:
        store = Path(tmp) / "store.zarr"
        root = zarr.open_group(store, mode="w", zarr_format=3, attributes=attrs_of(f))

        n_time = f[TIME_VAR].shape[0] if TIME_VAR in f else None
        if n_time is None:
            log.warning("{} missing: no 'time' dimension names", TIME_VAR)

        for name, d in f.items():
            if not isinstance(d, h5py.Dataset):
                log.warning("Skipping group {}", name)
                continue
            x = d[()]
            chunks, shards = chunking(x.shape, cfg)
            log.debug("{}: shape={} dtype={} chunks={} shards={}",
                      name, x.shape, x.dtype, chunks, shards)
            a = root.create_array(
                name, shape=x.shape, dtype=x.dtype, chunks=chunks, shards=shards,
                compressors=compressor,  # shuffle chosen from the dtype
                dimension_names=dim_names(x.shape, n_time), attributes=attrs_of(d))
            a[...] = x

        zarr.consolidate_metadata(store)
        zip_store(store, dst)

    mb_in, mb_out = src.stat().st_size / 1e6, dst.stat().st_size / 1e6
    log.info("{:.1f} MB -> {:.1f} MB (ratio {:.2f})", mb_in, mb_out, mb_in / mb_out)


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    logfile = setup_logging(TASK, cfg.paths.logs, args.level or cfg.log_level)

    dst = args.dst or cfg.paths.clean / f"{args.src.stem}.zarr.zip"
    logger.info("Log file: {}", logfile)
    logger.info("Config: {}", cfg)
    logger.info("{} -> {}", args.src, dst)
    try:
        convert(args.src, dst, cfg)
    except Exception:
        logger.exception("Run failed")
        raise
    finally:
        logger.complete()


if __name__ == "__main__":
    main()
