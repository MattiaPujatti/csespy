import math
from pathlib import Path
import zarr
from loguru import logger
from zarr.codecs import BloscCodec

from .load import load_h5


CHUNK_ROWS = 128  # rows per chunk along the first axis

def _fmt_size(n: int) -> str:
    """Bytes -> human-readable size, e.g. 912248 -> '912.2 kB'."""
    for unit in ("B", "kB", "MB", "GB"):
        if n < 1000 or unit == "GB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1000


def _dimension_names(shape: tuple, n_time: int | None) -> list[str]:
    """Dimension names for xarray: "time" for the time axis, "n<size>" for the others."""
    first = "time" if shape[0] == n_time else f"n{shape[0]}"
    return [first] + [f"n{s}" for s in shape[1:]]


@logger.catch(reraise=True)
def h5_to_zarr(h5_path, dest_dir) -> Path:
    """Convert a CSES .h5 file into a zipped Zarr v3 store, losslessly.

    Every root dataset keeps its name, shape, dtype and attributes. Chunks of CHUNK_ROWS
    rows along the first axis (whole extent along the others), all the chunks of a variable
    in one shard, Blosc zstd level 9 with byte shuffle.

    The store is written directly into the zip, every object exactly once (a zip cannot
    overwrite entries), without consolidated metadata. It goes to ``<name>.zarr.zip.partial``
    and is renamed only when complete; on error the partial file is removed. Read it with
    ``xr.open_zarr(zarr.storage.ZipStore(path, mode="r"), consolidated=False)``.

    Args:
        h5_path (str | pathlib.Path): The .h5 file to convert.
        dest_dir (str | pathlib.Path): Output folder (created if missing).

    Returns:
        pathlib.Path: The written ``<dest_dir>/<h5 name>.zarr.zip``.

    Raises:
        FileNotFoundError: The file does not exist (from :func:`load_h5`).
        OSError: The file is not HDF5, is truncated or corrupted, or has no datasets at the
            root (from :func:`load_h5`), or the output cannot be written.

    Example:
        >>> h5_to_zarr("CSES_01_EFD_1_..._000.h5", "zarr_out")
        PosixPath('zarr_out/CSES_01_EFD_1_..._000.zarr.zip')
    """
    h5_path, dest_dir = Path(h5_path), Path(dest_dir)
    out = dest_dir / f"{h5_path.stem}.zarr.zip"
    logger.debug(f"Converting {h5_path.name}")

    data, attrs = load_h5(h5_path, rename=False)  # the archive keeps the original h5 names
    n_time = len(data["UTC_TIME"]) if "UTC_TIME" in data else None
    compressor = BloscCodec(cname="zstd", clevel=9, shuffle="shuffle")

    dest_dir.mkdir(parents=True, exist_ok=True)
    partial = out.with_name(out.name + ".partial")
    store = zarr.storage.ZipStore(partial, mode="w")
    try:
        root = zarr.open_group(store, mode="w", zarr_format=3, attributes=attrs["file"])
        for name, x in data.items():
            if x.ndim == 0:  # scalar dataset: nothing to chunk
                root.create_array(name, shape=(), dtype=x.dtype, compressors=(compressor,),
                                  attributes=attrs[name])[...] = x
                continue
            rows = min(CHUNK_ROWS, max(x.shape[0], 1))
            shard_rows = max(math.ceil(x.shape[0] / rows), 1) * rows  # a multiple of the chunk
            arr = root.create_array(
                name, shape=x.shape, dtype=x.dtype,
                chunks=(rows, *x.shape[1:]), shards=(shard_rows, *x.shape[1:]),
                compressors=(compressor,), fill_value=0,
                dimension_names=_dimension_names(x.shape, n_time), attributes=attrs[name])
            arr[...] = x  # whole array at once: each shard written once
        store.close()
    except BaseException:
        store.close()
        partial.unlink(missing_ok=True)
        raise
    partial.replace(out)

    old, new = h5_path.stat().st_size, out.stat().st_size
    logger.debug(f"{h5_path.name}: compression ratio {old / new:.1f}x "
                 f"({_fmt_size(old)} -> {_fmt_size(new)})")
    return out
