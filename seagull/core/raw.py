"""Raw decoding: camera file in, scene-linear Rec.2020 float32 RGB out."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import rawpy

from .focus import FocusArea, read_focus
from .metadata import Metadata, read_metadata

RAW_EXTENSIONS = (".nef", ".arw")


class RawError(Exception):
    """The file could not be decoded as a raw photo."""


@dataclass(frozen=True)
class Photo:
    path: Path
    pixels: np.ndarray  # H x W x 3, float32, linear Rec.2020, 1.0 = sensor white
    metadata: Metadata
    focus: tuple[FocusArea, ...] = ()


def load_raw(path) -> Photo:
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
            )
            flip = raw.sizes.flip
    except (rawpy.LibRawError, OSError) as exc:
        raise RawError(f"Cannot read {path.name} as a raw photo: {exc}") from exc
    pixels = rgb16.astype(np.float32)
    pixels *= 1.0 / 65535.0
    height, width = pixels.shape[:2]
    return Photo(path, pixels, read_metadata(path), read_focus(path, width, height, flip))
