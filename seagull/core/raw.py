"""Raw decoding: camera file in, scene-linear Rec.2020 float32 RGB out."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import rawpy

from .focus import FocusArea, read_focus
from .metadata import Metadata, read_metadata

RAW_EXTENSIONS = (".nef", ".arw")
STACK_SUFFIX = ".seagull.tif"  # a burst combined by `stack.py`


def bare_name(path) -> str:
    """File name without its ending, for naming exports."""
    path = Path(path)
    return path.name[:-len(STACK_SUFFIX)] if is_stack(path) else path.stem


def is_stack(path) -> bool:
    return str(path).lower().endswith(STACK_SUFFIX)


class RawError(Exception):
    """The file could not be decoded as a raw photo."""


@dataclass(frozen=True)
class Photo:
    path: Path
    pixels: np.ndarray  # H x W x 3, float32, linear Rec.2020, 1.0 = sensor white
    metadata: Metadata
    focus: tuple[FocusArea, ...] = ()
    frames: int = 1  # more than one for a stacked burst


def decode(path, half_size=False) -> np.ndarray:
    """Decode a raw file to pixels only. Half size is faster and skips interpolation."""
    path = Path(path)
    try:
        with rawpy.imread(str(path)) as raw:
            # Every per-image automatic adjustment is off, so that the same edit
            # gives the same result on every frame of a shoot.
            rgb16 = raw.postprocess(
                gamma=(1, 1),
                no_auto_bright=True,
                adjust_maximum_thr=0.0,
                use_camera_wb=True,
                output_bps=16,
                output_color=rawpy.ColorSpace.Rec2020,
                half_size=half_size,
            )
    except (rawpy.LibRawError, OSError) as exc:
        raise RawError(f"Cannot read {path.name} as a raw photo: {exc}") from exc
    pixels = rgb16.astype(np.float32)
    pixels *= 1.0 / 65535.0
    return pixels


def load_raw(path) -> Photo:
    path = Path(path)
    pixels = decode(path)
    with rawpy.imread(str(path)) as raw:  # reads the header only
        flip = raw.sizes.flip
    height, width = pixels.shape[:2]
    return Photo(path, pixels, read_metadata(path), read_focus(path, width, height, flip))
