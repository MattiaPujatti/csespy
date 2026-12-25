"""Static description of CSES spacecrafts and their Level-2 products.
 
Terms follow the CSES L2/2A data manual: a product is one kind of L2 file,
identified by the instrument code and instrument number in its filename
(Table 3.2-1).
"""

from dataclasses import dataclass, field


@dataclass(frozen=True, slots=True, kw_only=True)
class Product:
    """A Level-2 data product for one scientific instrument.

    Attributes:
        key (str): Short identifier
        instrument (str): Instrument code as in filenames
        instrument_no (str): Instrument number as in filenames
    """
    key: str
    instrument: str
    instrument_no: str
    rename: dict[str, str] = field(default_factory=dict)  # h5 name -> new name


@dataclass(frozen=True, slots=True, kw_only=True)
class WaveProduct(Product):
    """EFD/SCM payloads: electromagnetic waveforms and spectra
    relative to a frequency band (VLF, ULF, ...)

    Attributes:
        band (str): Frequency band
        waveform (dict[str, str]): Waveform datasets in the file, mapped to
            field components, e.g. {"A121_W": "Ex"}. Empty if the file holds
            no waveforms.
        spectra (dict[str, str]): Onboard power-spectrum datasets in the file,
            mapped to field components, e.g. {"A121_P": "Ex"}. Empty if the
            file holds no spectra.
    """
    band: str
    waveform: dict[str, str] = field(default_factory=dict)
    spectra: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class SpaceCraft:
    """One CSES spacecraft and its products.

    Attributes:
        name (str): e.g. "CSES01"
        products (tuple[Product, ...]): All available products for the spacecraft
    """
    name: str
    products: tuple[Product, ...]

    def __post__init__(self):
        p_keys = [p.key for p in self.products]
        p_ids = [(p.instrument, p.instrument_no) for p in self.products]
        for k, names in p_keys, p_ids:
            duplicates = sorted({i for i in names if names.count(i) > 1})
            if duplicates:
                raise ValueError(f"{self.name}: duplicate product {k}: {duplicates}")

    @property
    def keys(self) -> tuple[str, ...]:
        return tuple(p.key for p in self.products)

    def get_product_by_key(self, key: str) -> Product:
        """Retrieve specified product."""
        for p in self.products:
            if p.key == key:
                return p
        raise KeyError(f"{self.name}: unknown product {key!r}")

    def get_product(self, instrument: str, instrument_no: str) -> Product:
        """Return the product for the instrument fields of a filename.""" 
        for p in self.products:
            if (p.instrument, p.instrument_no) == (instrument, instrument_no):
                return p
        raise KeyError(f"{self.name}: unknown product {instrument}_{instrument_no}")


def _efd(instrument_no, band, code, tag="", waveform=("W",), spectra=("P",)):
    """Build an EFD product with dataset name convention <code><component><tag>_<suffix>.
     
    Args:
        instrument_no (str): Instrument number in filenames
        band (str): Frequency band, e.g. "ELF"
        code (str): Item code of the band (manual, Appendix I), e.g. "A12".
        tag (str, optional): Marker after the component digit, e.g. "e"
            for CSES-02 VLFe. Defaults to "".
        waveform (tuple[str, ...], optional): Waveform suffixes; empty if
            no waveform (CSES02 HF). Defaults to ("W",).
        spectra (tuple[str, ...], optional): Spectrum suffixes; empty if
            no spectra. Defaults to ("P",).
 
    Returns:
        WaveProduct: The product, with its dataset maps filled in.

    Examples:
        >>> p = _efd("2", "ELF", "A12")
        >>> p.waveform
            {'A121_W': 'Ex', 'A122_W': 'Ey', 'A123_W': 'Ez'}
        >>> p.spectra
            {'A121_P': 'Ex_P', 'A122_P': 'Ey_P', 'A123_P': 'Ez_P'}
        >>> _efd("4", "VLFe", "A13", tag="e", spectra=("Pm",)).spectra
            {'A131e_Pm': 'Ex_Pm', 'A132e_Pm': 'Ey_Pm', 'A133e_Pm': 'Ez_Pm'}
     
    """
    components = ("Ex", "Ey", "Ez")
    names = [f"{code}{i}{tag}" for i in (1, 2, 3)]
    wf = {f"{n}_{s}": c if s == "W" else f"{c}_{s}" for n, c in zip(names, components) for s in waveform}
    sp = {f"{n}_{s}": f"{c}_{s}" for n, c in zip(names, components) for s in spectra}
    return WaveProduct(
        key=f"EFD_{band}",
        instrument="EFD",
        instrument_no=instrument_no,
        band=band,
        waveform={f"{n}_{s}": c if s == "W" else f"{c}_{s}"
                  for n, c in zip(names, components) for s in waveform},
        spectra={f"{n}_{s}": f"{c}_{s}"
                 for n, c in zip(names, components) for s in spectra},
        rename={**wf, **sp},
    )


CSES01 = SpaceCraft("CSES01",(
    _efd("1", "ULF", "A11"),
    _efd("2", "ELF", "A12"),
    _efd("3", "VLF", "A13"),
    _efd("4", "HF", "A14"),
))

# TODO: untested, no data available yet
CSES02 = SpaceCraft("CSES02",(
    _efd("1", "ULF", "A11", spectra=()),
    _efd("2", "ELF", "A12", spectra=()),
    _efd("3", "VLF", "A13", spectra=("Pm", "Pd", "Pk")),
    _efd("4", "VLFe", "A13", tag="e", spectra=("Pm", "Pd", "Pk")),
    _efd("5", "HF", "A15", waveform=(), spectra=("Pm", "Pd", "Pk"))
))


SPACECRAFT: dict[str, SpaceCraft] = {sc.name: sc for sc in (CSES01, CSES02)}
