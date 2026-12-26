"""Capture information carried from the raw file into exports."""

from dataclasses import dataclass, field
from pathlib import Path

from PIL import Image

# Only these tags are copied. Raw files also hold thumbnails, maker notes and an
# orientation flag, which would all be wrong in an exported file.
_MAIN_TAGS = (0x010F, 0x0110, 0x0132, 0x013B, 0x8298)  # make model date artist copyright
_EXIF_TAGS = (
    0x829A, 0x829D, 0x8822, 0x8827, 0x9003, 0x9004, 0x9204, 0x9207, 0x9209,
    0x920A, 0xA405, 0xA432, 0xA433, 0xA434,
)  # exposure, aperture, program, ISO, dates, bias, metering, flash, focal length, lens
_EXIF_IFD = 0x8769


@dataclass(frozen=True)
class Metadata:
    main: dict = field(default_factory=dict)
    exif: dict = field(default_factory=dict)

    @property
    def summary(self) -> str:
        parts = []
        if model := self.main.get(0x0110):
            parts.append(str(model))
        if focal := self.exif.get(0x920A):
            parts.append(f"{float(focal):g} mm")
        if aperture := self.exif.get(0x829D):
            parts.append(f"f/{float(aperture):g}")
        if shutter := self.exif.get(0x829A):
            seconds = float(shutter)
            parts.append(f"{seconds:g} s" if seconds >= 0.3 else f"1/{1 / seconds:.0f} s")
        if iso := self.exif.get(0x8827):
            parts.append(f"ISO {iso[0] if isinstance(iso, tuple) else iso}")
        return "  ·  ".join(parts)

    def to_exif(self) -> Image.Exif:
        exif = Image.Exif()
        for tag, value in self.main.items():
            exif[tag] = value
        exif.get_ifd(_EXIF_IFD).update(self.exif)
        return exif


def _clean(value):
    return value.strip("\0 ") if isinstance(value, str) else value


def read_metadata(path: Path) -> Metadata:
    """Read capture metadata. Missing metadata never stops a photo from opening."""
    try:
        with open(path, "rb") as fh:
            exif = Image.Exif()
            exif.load(b"Exif\0\0" + fh.read(1 << 20))
        sub = exif.get_ifd(_EXIF_IFD)
        return Metadata(
            {t: v for t in _MAIN_TAGS if (v := _clean(exif.get(t)))},
            {t: _clean(sub[t]) for t in _EXIF_TAGS if sub.get(t) is not None},
        )
    except Exception:
        return Metadata()
