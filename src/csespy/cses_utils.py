"""Helpers specific to CSES-01 files."""
import os
from datetime import datetime
from pathlib import Path
from fnmatch import fnmatchcase

from loguru import logger

from .params import SPACECRAFT, Product


#TODO: deprecated
## Channel names by (instrument, instrument number), from the CSES L2 manual
## (Table 3.2-1). HPM 5 and 6 come from csespy only, not from the manual.
#CHANNELS = {
#    ("EFD", "1"): "EFD_ULF", ("EFD", "2"): "EFD_ELF",
#    ("EFD", "3"): "EFD_VLF", ("EFD", "4"): "EFD_HF",
#    ("SCM", "1"): "SCM_ULF", ("SCM", "2"): "SCM_ELF", ("SCM", "3"): "SCM_VLF",
#    ("HPM", "1"): "HPM_FGM1", ("HPM", "2"): "HPM_FGM2", ("HPM", "3"): "HPM_CDSM",
#    ("HPM", "5"): "HPM_FGM_1Hz", ("HPM", "6"): "HPM_CDSM_1Hz",     # only in csespy, not in documentation
#    ("HEP", "1"): "HEPP_L", ("HEP", "2"): "HEPP_H",
#    ("HEP", "3"): "HEPD", ("HEP", "4"): "HEPP_X",
#    ("LAP", "1"): "LAP_50mm", ("LAP", "2"): "LAP_10mm",
#}

# Underscore-separated fields, in order. Edit this list if the layout changes.
FILENAME_FIELDS = [
    "mission",        # CSES
    "satellite",      # 01
    "instrument",     # EFD, SCM, HPM, HEP, LAP, ...
    "instrument_no",  # 1, 2, 3, ...
    "level",          # L02
    "item",           # A1..A5: observation item group
    "orbit_dir",      # 05058 + 1: orbit number + direction (decoded, not returned)
    "start_date",     # YYYYMMDD
    "start_time",     # hhmmss
    "end_date",       # YYYYMMDD
    "end_time",       # hhmmss
    "station",        # 000: receiving station code
]

DIRECTIONS = {0: "descending", 1: "ascending"}

# Accepted extensions: raw h5, archived zarr, or a bare name.
FILE_EXTENSIONS = (".h5", ".zarr.zip")


def _to_datetime(date, time):
    """Return a datetime from 'YYYYMMDD' and 'hhmmss', or None if invalid."""
    try:
        return datetime.strptime(date + time, "%Y%m%d%H%M%S")
    except (TypeError, ValueError):
        return None


def parse_cses_filename(path):
    """Decode a CSES L02 filename (.h5, .zarr.zip or no extension) into its components.

    Expected layout (manual §3.2):
    `CSES_01_<INSTR>_<No>_L02_<A#>_<ORBIT><dir>_<start date>_<start time>_<end date>_<end time>_<station>[.h5 | .zarr.zip]`,
    e.g. `CSES_01_EFD_3_L02_A1_050581_20190101_001006_20190101_004451_000.h5`.

    Fields are mapped by position from `FILENAME_FIELDS`, so a layout change
    only needs that list updated. A warning is logged when the filename does
    not match the expected layout; whatever could be decoded is still returned.

    Args:
        path (str | Path): Filename or full path, with or without extension.

    Returns:
        dict: Raw fields named as in `FILENAME_FIELDS` (except `orbit_dir`), plus the derived keys
            `extension`, `channel`, `orbit`, `direction`, `start`,
            `end` (datetime or None)
            and `valid` (True if the filename matched the expected layout).
    """
    # Split at the first dot so multi-part extensions like ".zarr.zip" stay whole.
    name = Path(path).name
    stem, dot, ext = name.partition(".")
    extension = dot + ext
    tokens = stem.split("_")

    info = dict(zip(FILENAME_FIELDS, tokens))
    info["filename"] = name
    info["extension"] = extension
    if len(tokens) > len(FILENAME_FIELDS):
        info["extra"] = tokens[len(FILENAME_FIELDS):]

    problems = [] 
    if len(tokens) != len(FILENAME_FIELDS):
        problems.append(f"{len(tokens)} fields instead of {len(FILENAME_FIELDS)}")

    # Derived, human-readable values
    key = (info.get("instrument"), info.get("instrument_no"))
    sc = SPACECRAFT.get(info.get("mission") + info.get("satellite"))
    product = sc.get_product(*key)
    info["channel"] = product.key
    if info["channel"] is None:
        problems.append(f"unknown channel {key}")

    orbit_dir = info.pop("orbit_dir", "")  # split into orbit + direction
    
    if orbit_dir.isdigit() and len(orbit_dir) >= 2:
        info["orbitn"] = orbit_dir
        info["orbit"] = int(orbit_dir[:-1])
        info["direction"] = int(orbit_dir[-1])
    else:
        info["orbit"] = info["direction"] = None
        problems.append(f"bad orbit field {orbit_dir!r}")

    info["start_ts"] = _to_datetime(info.get("start_date"), info.get("start_time"))
    info["end_ts"] = _to_datetime(info.get("end_date"), info.get("end_time"))
    if info["start_ts"] is None or info["end_ts"] is None:
        problems.append("bad start/end time")

    if extension not in FILE_EXTENSIONS:
        problems.append(f"unexpected extension {extension!r}")

    info["valid"] = not problems
    if problems:
        logger.warning(f"Unusual filename {name}: {'; '.join(problems)}")
    return info



def uniquefy(files, by=("channel", "orbit", "direction"), keep="longest"):
    """Keep one file per group of duplicate recordings.
    
    Files are grouped by the decoded fields in `by`. The default treats each
    half-orbit of each channel as one recording. Invalid filenames are dropped.

    Args:
        files (list[str | Path]): Filenames or paths.
        by (tuple[str]): Keys of decoded filename to group by.
        keep (str | callable): Which file to keep in each group:
            - "longest": the longest time span (default).
            - "first": the first one in the list.
            - a function taking a decoded-info dict and returning a score
                that can be sorted; the highest score is kept. Return a tuple
                to break ties, e.g. prefer station "000", then the longest:
                `lambda i: (i["station"] == "000", i["end_ts"] - i["start_ts"])`.
                On equal scores, the file that comes first in `files` wins.

    Returns:
        list: One entry of `files` per group, in order of first appearance.
    """
    # TODO: check the output format, if you need parsed filenames here and if you need full list
    if keep == "longest":
        score = lambda info: info["end_ts"] - info["start_ts"]
    elif keep == "first":
        score = lambda info: 0
    elif callable(keep):
        score = keep
    else:
        raise ValueError(f"keep must be 'longest', 'first' or a callable, not {keep!r}")

    groups = {}  # key -> [(file, info), ...]
    for f in files:
        info = parse_cses_filename(f)
        if info["valid"]:
            groups.setdefault(tuple(info[k] for k in by), []).append((f, info))
    return [max(group, key=lambda fi: score(fi[1]))[0] for group in groups.values()]



def find_files(root, contains: str | list[str] = [], recursive: bool = False, ignore_subtree: list[str] = [".*"]):
    """List CSES files under `root`, sorted by path.

    Names are not decoded here, to check validity pass the result to 
    decode_cses_filename.

    Args:
        root (str | Path): Folder to search.
        contains (str | list[str], optional): Substring(s) the name must
            contain, any one of them (e.g. "EFD_3", or an orbit number).
            Defaults to None (no filter).
        recursive (bool, optional): Also search subfolders. Symlinked
            folders are not followed. Defaults to False.
        ignore_subtree (list[str], optional): Subfolders to skip, with
            everything below them. Each pattern is matched (case-sensitive,
            shell-style wildcards) against the folder name at any depth,
            e.g. "old" or "tmp*", and against its path relative to `root`,
            e.g. "EFD/2019". In wildcards, "*" also matches "/". Only used
            when `recursive` is True; `root` itself is never skipped.
            Defaults to [".*"] (skip hidden dirs).

    Returns:
        list[Path]: Matching files.

    Raises:
        FileNotFoundError: `root` does not exist or is not a dir.
        TypeError: `contains` or `ignore_subtree` are not of valid format.
    """
    root = Path(root)
    if (not root.exists()) or (not root.is_dir()):
        raise FileNotFoundError(f"Path does not exists or is not a directory: {root}")
    
    if isinstance(contains, str):
        contains = (contains,)
    elif isinstance(contains, (list, tuple, set)) and all(isinstance(s, str) for s in contains):
        contains = tuple(contains)
    else:
        raise TypeError(f"contains must be a str or a list/tuple/set of str, got {contains!r}")

    if not (isinstance(ignore_subtree, list) and all(isinstance(p, str) for p in ignore_subtree)):
        raise TypeError(f"ignore_subtree must be a list of str, got {ignore_subtree!r}")

    def matches(name):
        return name.startswith("CSES_") and (not contains or any(s in name for s in contains))

    def ignored(dirpath, name):
        rel = Path(dirpath, name).relative_to(root).as_posix()
        return any(fnmatchcase(name, p) or fnmatchcase(rel, p) for p in ignore_subtree)
    
    found = []
    for dirpath, dirnames, filenames in os.walk(
            root, onerror=lambda e: logger.warning("Cannot read {}: {}", e.filename, e.strerror)):
        
        # zarr folders not yet supported
        for d in dirnames:
            if d.endswith(".zarr") and matches(d):
                logger.warning("Unzipped zarr store not supported, skipping: {}", os.path.join(dirpath, d))
        dirnames[:] = [d for d in dirnames if not d.endswith(".zarr") and not ignored(dirpath, d)]

        found.extend(Path(dirpath, name) for name in filenames
                     if name.endswith(FILE_EXTENSIONS) and matches(name))
        if not recursive:
            break
    found =  [Path(p) for p in sorted(found)]
    logger.debug("Found {n} files in {folder}.", n=len(found), folder=root)
    
    return found


def get_product_from_filename(path: str | Path) -> Product:
    """Return the Product (from params) matching a CSES filename
    (satellite, instrument, number).
    """
    name = Path(path).name
    info = parse_cses_filename(name)
    mission, satellite = info.get("mission"), info.get("satellite")
    instrument, instrument_no = info.get("instrument"), info.get("instrument_no")
    if not (mission and satellite and instrument and instrument_no):
        raise ValueError(f"cannot read mission/satellite/instrument from {name!r}")
    sc_name = mission + satellite
    if sc_name not in SPACECRAFT:
        raise KeyError(f"unknown spacecraft {sc_name!r} in {name!r}")
    return SPACECRAFT[sc_name].get_product(instrument, instrument_no)
