"""Helpers specific to CSES-01 files."""
from datetime import datetime
from pathlib import Path

from loguru import logger


# Channel names by (instrument, instrument number), from the CSES L2 manual
# (Table 3.2-1). HPM 5 and 6 come from csespy only, not from the manual.
CHANNELS = {
    ("EFD", "1"): "EFD ULF", ("EFD", "2"): "EFD ELF",
    ("EFD", "3"): "EFD VLF", ("EFD", "4"): "EFD HF",
    ("SCM", "1"): "SCM ULF", ("SCM", "2"): "SCM ELF", ("SCM", "3"): "SCM VLF",
    ("HPM", "1"): "HPM FGM1", ("HPM", "2"): "HPM FGM2", ("HPM", "3"): "HPM CDSM",
    ("HPM", "5"): "HPM FGM 1Hz", ("HPM", "6"): "HPM CDSM 1Hz",     # only in csespy, not in documentation
    ("HEP", "1"): "HEPP-L", ("HEP", "2"): "HEPP-H",
    ("HEP", "3"): "HEPD", ("HEP", "4"): "HEPP-X",
    ("LAP", "1"): "LAP 50mm", ("LAP", "2"): "LAP 10mm",
}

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

DIRECTIONS = {"0": "descending", "1": "ascending"}

# Accepted extensions: raw h5, archived zarr, or a bare name.
EXTENSIONS = (".h5", ".zarr.zip", "")


def _to_datetime(date, time):
    """Return a datetime from 'YYYYMMDD' and 'hhmmss', or None if invalid."""
    try:
        return datetime.strptime(date + time, "%Y%m%d%H%M%S")
    except (TypeError, ValueError):
        return None


def decode_cses_filename(path):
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
    info["channel"] = CHANNELS.get(key)
    if info["channel"] is None:
        problems.append(f"unknown channel {key}")

    orbit_dir = info.pop("orbit_dir", "")  # split into orbit + direction, raw token dropped
    if orbit_dir.isdigit() and len(orbit_dir) >= 2:
        info["orbit"] = int(orbit_dir[:-1])
        info["direction"] = DIRECTIONS.get(orbit_dir[-1])
    else:
        info["orbit"] = info["direction"] = None
        problems.append(f"bad orbit field {orbit_dir!r}")

    info["start_ts"] = _to_datetime(info.get("start_date"), info.get("start_time"))
    info["end_ts"] = _to_datetime(info.get("end_date"), info.get("end_time"))
    if info["start_ts"] is None or info["end_ts"] is None:
        problems.append("bad start/end time")

    if extension not in EXTENSIONS:
        problems.append(f"unexpected extension {extension!r}")

    info["valid"] = not problems
    if problems:
        logger.warning(f"Unusual filename {name}: {'; '.join(problems)}")
    return info
