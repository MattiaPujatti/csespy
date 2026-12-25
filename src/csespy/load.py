from pathlib import Path
import h5py
import numpy as np
from loguru import logger

from .cses_utils import get_product_from_filename



def _attrs(obj) -> dict:
    """h5py attributes -> {name: value}. CSES h5 stores every attribute as a 1-element array of
    bytes (e.g. array([b'km'])): unwrap it and decode it to str (garbage bytes become '�').
    """
    out = {}
    for k, v in obj.attrs.items():
        if isinstance(v, np.ndarray) and v.size == 1:
            v = v.item()
        if isinstance(v, bytes):
            v = v.decode("ascii", errors="replace")
        out[k] = v
    return out



@logger.catch(reraise=True)
def load_h5(filename, variables=None, rename=False):
    """Load a CSES L02 .h5 file: the root-level datasets and all the attributes.

    Args:
        filename (str | pathlib.Path): Path to the .h5 file.
        variables (str | list[str] | None): Name or list of names of the datasets to
            read. Defaults to None, which reads all the root-level datasets.
        rename (bool): If enabled, rename h5 fields according to params mapping
            (e.g. "A121_W" -> "Ex"); datasets without an entry keep their name.
            Defaults to False.

    Returns:
        tuple[dict, dict]: ``(data, attrs)`` where
            - ``data``: dataset name -> ``numpy.ndarray``.
            - ``attrs``: ``"file"`` -> root attributes, and dataset name -> its attributes,
            for each dataset read.

    Raises:
        FileNotFoundError: The file does not exist.
        KeyError: A requested variable is not in the file.
        OSError: The file is not HDF5, is truncated or corrupted, or has no datasets at the root.

    Example:
        >>> data, attrs = load_h5(path, variables=["UTC_TIME", "GEO_LAT"])
        >>> attrs["file"]["ORBITNUM"]
        '13846'
    """
    path = Path(filename)
    if not path.is_file():
        raise FileNotFoundError(path)
    mapping = get_product_from_filename(path).rename if rename else {}
    try:
        datafile = h5py.File(path, "r")
    except OSError as e:  # not HDF5, truncated, damaged header
        raise OSError(f"{path}: cannot open as HDF5 ({e})") from e

    data, attrs = {}, {}
    with datafile:
        datasets = [k for k, v in datafile.items() if isinstance(v, h5py.Dataset)]
        groups = [k for k, v in datafile.items() if isinstance(v, h5py.Group)]
        if groups:
            logger.warning(f"{filename}: nested groups not read: {groups}")
        if not datasets:
            raise OSError(f"{filename}: no datasets at the root")
        if variables is None:
            names = datasets
        else:
            names = [variables] if isinstance(variables, str) else list(variables)
            missing = [k for k in names if k not in datasets]
            if missing:
                raise KeyError(f"{filename}: not in the file: {missing}; available: {datasets}")
        what = "root attributes"
        try:
            attrs["file"] = _attrs(datafile)
            for what in names:
                data[what] = datafile[what][()]
                attrs[what] = _attrs(datafile[what])
        except (OSError, RuntimeError, ValueError) as e:  # damaged data or attributes
            raise OSError(f"{filename}: cannot read {what} ({e})") from e


    if mapping:
        data = {mapping.get(k, k): v for k, v in data.items()}
        attrs = {mapping.get(k, k): v for k, v in attrs.items()}

    rows = f", {len(data['UTC_TIME'])} rows" if "UTC_TIME" in data else ""
    logger.debug(f"{filename} loaded: {len(data)} datasets{rows}")
    return data, attrs
