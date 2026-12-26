"""Display-linear Rec.2020 to sRGB, and writing TIFF and JPEG files."""

import os
from pathlib import Path

import cv2
import numpy as np
import tifffile
from PIL import Image, ImageCms

from .edits import Edits
from .raw import RAW_EXTENSIONS, Photo

_REC2020_TO_SRGB = np.array(
    [
        [1.660491, -0.587641, -0.072850],
        [-0.124550, 1.132900, -0.008349],
        [-0.018151, -0.100579, 1.118730],
    ],
    dtype=np.float32,
)
FORMATS = {".jpg": "JPEG", ".jpeg": "JPEG", ".tif": "TIFF", ".tiff": "TIFF"}


def to_srgb(image) -> np.ndarray:
    """Encode as sRGB, float32 in 0..1."""
    rgb = np.clip(cv2.transform(image, _REC2020_TO_SRGB), 0, 1)
    curved = np.float32(1.055) * cv2.pow(rgb, 1 / 2.4) - np.float32(0.055)
    return np.where(rgb <= 0.0031308, rgb * np.float32(12.92), curved)


def to_uint(image, dtype) -> np.ndarray:
    return (image * np.iinfo(dtype).max + 0.5).astype(dtype)


def export(photo: Photo, edits: Edits, destination, quality: int = 92) -> Path:
    """Render at full size. The extension picks 8-bit JPEG or 16-bit TIFF."""
    destination = Path(destination)
    suffix = destination.suffix.lower()
    if suffix in RAW_EXTENSIONS or suffix not in FORMATS:
        raise ValueError(f"Cannot export to {destination.name}: use .jpg or .tif")
    encoded = to_srgb(edits.render(photo.pixels))
    # Write beside the destination, then move, so a failed export never leaves
    # half a file or destroys an earlier one.
    temp = destination.with_name(f".{destination.name}.part")
    try:
        if FORMATS[suffix] == "JPEG":
            Image.fromarray(to_uint(encoded, np.uint8)).save(
                temp, "JPEG", quality=quality, subsampling=0,
                icc_profile=_srgb_profile(), exif=photo.metadata.to_exif(),
            )
        else:
            _write_tiff(temp, to_uint(encoded, np.uint16), photo)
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
