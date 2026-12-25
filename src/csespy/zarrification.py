import math
import zipfile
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


def check_zarr_zip(path) -> str | None:
    """Check that a .zarr.zip is intact and readable.

    Reads every zip entry and verifies its CRC32 (catches truncated files and corrupted
    chunks), then opens the store with zarr and checks that it
    contains at least one array.

    Args:
        path (str | pathlib.Path): The .zarr.zip to check.

    Returns:
        str | None: None if the file is intact, otherwise the reason it is not.
    """
    try:
        with zipfile.ZipFile(path) as zf:
            bad = zf.testzip()  # reads every entry and checks its CRC32
        if bad:
            return f"corrupted entry {bad}"
        with zarr.storage.ZipStore(path, mode="r") as store:
            g = zarr.open_group(store, mode="r", use_consolidated=False)
            if not any(True for _ in g.arrays()):
                return "no arrays"
    except Exception as e:
        return f"{type(e).__name__}: {e}"
    return None


def scan_archive(directory) -> list[Path]:
    """Check every .zarr.zip under a folder (recursively) with :func:`check_zarr_zip`.

    Each bad file is logged as a warning, and so is every leftover ``.zarr.zip.partial``
    from an interrupted conversion. Nothing is modified or deleted.

    Args:
        directory (str | pathlib.Path): Root folder of the archive.

    Returns:
        list[pathlib.Path]: The .zarr.zip files that failed the check.
    """
    directory = Path(directory)
    files = sorted(directory.rglob("*.zarr.zip"))
    bad = []
    for p in files:
        reason = check_zarr_zip(p)
        if reason:
            logger.warning(f"{p}: {reason}")
            bad.append(p)
    for p in sorted(directory.rglob("*.zarr.zip.partial")):
        logger.warning(f"{p}: leftover from an interrupted conversion")
    logger.info(f"{directory}: scanned {len(files)} files, {len(bad)} bad")
    return bad
