"""Display-linear Rec.2020 to sRGB, and writing TIFF and JPEG files."""

import os
from pathlib import Path

import cv2
import numpy as np
import tifffile
from PIL import Image, ImageCms

from .edits import Edits
from .looks import encode
from .raw import RAW_EXTENSIONS, Photo, is_stack

_REC2020_TO_SRGB = np.array(
    [
        [1.660491, -0.587641, -0.072850],
        [-0.124550, 1.132900, -0.008349],
        [-0.018151, -0.100579, 1.118730],
    ],
    dtype=np.float32,
)
# Where the overlay starts, in finished 0..255 brightness.
HIGHLIGHT_FROM, SHADOW_TO = 205, 38
_RED, _BLUE = (255, 40, 40), (40, 90, 255)
FORMATS = {".jpg": "JPEG", ".jpeg": "JPEG", ".tif": "TIFF", ".tiff": "TIFF"}


def to_srgb(image) -> np.ndarray:
    """Encode as sRGB, float32 in 0..1."""
    rgb = np.clip(cv2.transform(image, _REC2020_TO_SRGB), 0, 1)
    return encode(rgb)


def to_uint(image, dtype) -> np.ndarray:
    return (image * np.iinfo(dtype).max + 0.5).astype(dtype)


def develop(pixels, edits: Edits, dtype, scale=1.0, marked=False) -> np.ndarray:
    """Apply the edits and return finished sRGB integers.

    `scale` is the size of `pixels` relative to the original photo. `marked` colours
    highlight and shadow areas, for the screen, and needs 8 bits.
    """
    def integers(image):
        out = to_uint(image, dtype)
        return mark_tones(out) if marked else out

    if edits.resize.long_edge == 0 and edits.sharpen.amount == 0:
        return edits.render(pixels, lambda image: integers(to_srgb(image)))
    return integers(edits.finish(edits.render(pixels, to_srgb), scale))


def mark_tones(rgb) -> np.ndarray:
    """Tint highlights red and shadows blue. Clipped pixels, which hold no detail in at
    least one channel (white) or in any channel (black), become solid."""
    light = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    out = rgb.copy()
    for area, colour, amount in (
        (light >= HIGHLIGHT_FROM, _RED, 0.4),
        (light <= SHADOW_TO, _BLUE, 0.4),
        (rgb.max(axis=2) == 255, _RED, 1.0),
        (rgb.max(axis=2) == 0, _BLUE, 1.0),
    ):
        out[area] = (rgb[area] * (1 - amount) + np.array(colour) * amount).astype(np.uint8)
    return out


def export(photo: Photo, edits: Edits, destination, quality: int = 92) -> Path:
    """Render at the size chosen in the edits. The extension picks 8-bit JPEG or 16-bit TIFF."""
    destination = Path(destination)
    suffix = destination.suffix.lower()
    protected = suffix in RAW_EXTENSIONS or is_stack(destination)
    if protected or suffix not in FORMATS:
        raise ValueError(f"Cannot export to {destination.name}: use .jpg or .tif")
    dtype = np.uint8 if FORMATS[suffix] == "JPEG" else np.uint16
    pixels = develop(photo.pixels, edits, dtype)
    # Write beside the destination, then move, so a failed export never leaves
    # half a file or destroys an earlier one.
    temp = destination.with_name(f".{destination.name}.part")
    try:
        if FORMATS[suffix] == "JPEG":
            Image.fromarray(pixels).save(
                temp, "JPEG", quality=quality, subsampling=0,
                icc_profile=_srgb_profile(), exif=photo.metadata.to_exif(),
            )
        else:
            _write_tiff(temp, pixels, photo)
        os.replace(temp, destination)
    finally:
        temp.unlink(missing_ok=True)
    return destination


def _srgb_profile() -> bytes:
    return ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()


def _write_tiff(path, pixels, photo):
    # Baseline TIFF text tags only; tifffile cannot write a nested EXIF block.
    tags = [
        (tag, "s", 0, str(value), True)
        for tag, value in photo.metadata.main.items()
        if tag != 0x0132 and str(value).isascii()
    ]
    date = photo.metadata.main.get(0x0132)
    tifffile.imwrite(
        path, pixels, photometric="rgb", metadata=None, software="Seagull",
        datetime=date, iccprofile=_srgb_profile(), extratags=tags,
    )
