"""The edit steps.

Each step is a small frozen dataclass holding its settings plus an `apply` that
maps a float32 linear RGB image to a new one. To add a feature, write a step and
put it in `edits.PIPELINE`; saving, batch and export pick it up from there.

`apply` never modifies its input. `per_pixel` says that each output pixel depends only on
the same input pixel, which lets the image be processed in small pieces.
"""

import math
from dataclasses import dataclass
from typing import ClassVar

import cv2
import numpy as np

from .looks import available_looks, load_look


def _number(value, low, high, name):
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    return min(max(value, low), high)


@dataclass(frozen=True)
class Exposure:
    """Multiply linear light by 2^ev, as darktable's exposure module does."""

    key: ClassVar[str] = "exposure"
    per_pixel: ClassVar[bool] = True
    LIMIT: ClassVar[float] = 5.0
    ev: float = 0.0

    def __post_init__(self):
        object.__setattr__(self, "ev", _number(self.ev, -self.LIMIT, self.LIMIT, "Exposure"))

    def apply(self, image):
        return image if self.ev == 0 else image * np.float32(2.0**self.ev)


@dataclass(frozen=True)
class Rotate:
    """Quarter turns (lossless) followed by a fine straighten. Clockwise is positive.

    Straightening crops to the largest centred rectangle with the photo's own
    proportions, so no empty corners show.
    """

    key: ClassVar[str] = "rotate"
    per_pixel: ClassVar[bool] = False
    LIMIT: ClassVar[float] = 15.0
    STEP: ClassVar[float] = 0.05
    quarter_turns: int = 0
    angle: float = 0.0

    def __post_init__(self):
        angle = _number(self.angle, -self.LIMIT, self.LIMIT, "Angle")
        angle = round(round(angle / self.STEP) * self.STEP, 2) + 0.0  # + 0.0 drops -0.0
        object.__setattr__(self, "quarter_turns", int(self.quarter_turns) % 4)
        object.__setattr__(self, "angle", angle)

    def apply(self, image):
        if self.quarter_turns:
            image = np.ascontiguousarray(np.rot90(image, -self.quarter_turns))
        if self.angle == 0:
            return image
        height, width = image.shape[:2]
        out_w, out_h = self.cropped_size(width, height)
        theta = math.radians(self.angle)
        cos, sin = math.cos(theta), math.sin(theta)
        # Output pixel -> source pixel, about the two image centres.
        cx, cy = (width - 1) / 2, (height - 1) / 2
        ox, oy = (out_w - 1) / 2, (out_h - 1) / 2
        matrix = np.array(
            [[cos, sin, cx - cos * ox - sin * oy], [-sin, cos, cy + sin * ox - cos * oy]]
        )
        rotated = cv2.warpAffine(
            image, matrix, (out_w, out_h),
            flags=cv2.INTER_LANCZOS4 | cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_REPLICATE,
        )
        return np.maximum(rotated, 0, out=rotated)  # Lanczos can undershoot below black

    def output_size(self, width, height):
        if self.quarter_turns % 2:
            width, height = height, width
        return self.cropped_size(width, height) if self.angle else (width, height)

    def map_point(self, x, y, width, height):
        """Where a point of the unrotated photo lands. All positions are fractions."""
        for _ in range(self.quarter_turns):
            x, y, width, height = 1 - y, x, height, width
        out_w, out_h = self.cropped_size(width, height) if self.angle else (width, height)
        theta = math.radians(self.angle)
        dx, dy = (x - 0.5) * width, (y - 0.5) * height
        return (
            0.5 + (math.cos(theta) * dx - math.sin(theta) * dy) / out_w,
            0.5 + (math.sin(theta) * dx + math.cos(theta) * dy) / out_h,
        )

    def cropped_size(self, width, height):
        theta = math.radians(abs(self.angle))
        cos, sin = math.cos(theta), math.sin(theta)
        scale = min(width / (width * cos + height * sin), height / (width * sin + height * cos))
        return max(1, int(width * scale)), max(1, int(height * scale))


@dataclass(frozen=True)
class Tone:
    """Map scene light to display light.

    "standard" is a sigmoid whose two constants were fitted by eye to the D500 and
    A7 II in-camera JPEGs, so photos open looking normal. Sensor white stays white.
    "linear" applies no curve and looks flat and dark.
    """

    key: ClassVar[str] = "tone"
    per_pixel: ClassVar[bool] = True
    CURVES: ClassVar[tuple] = ("standard", "linear")
    CONTRAST: ClassVar[float] = 1.35
    PIVOT: ClassVar[float] = 0.115
    curve: str = "standard"

    def __post_init__(self):
        if self.curve not in self.CURVES:
            raise ValueError(f"Unknown tone curve {self.curve!r}")

    def apply(self, image):
        if self.curve == "linear":
            return image
        powered = cv2.pow(np.clip(image, 0, 1), self.CONTRAST)
        return powered * np.float32(1 + self.PIVOT) / (powered + np.float32(self.PIVOT))


@dataclass(frozen=True)
class Look:
    """A film look read from a Lightroom preset, blended in by `strength` percent."""

    key: ClassVar[str] = "look"
    per_pixel: ClassVar[bool] = True
    NONE: ClassVar[str] = ""
    name: str = NONE
    strength: float = 100.0

    def __post_init__(self):
        if self.name != self.NONE and self.name not in available_looks():
            raise ValueError(f"Unknown look {self.name!r}")
        object.__setattr__(self, "strength", _number(self.strength, 0, 100, "Strength"))

    def apply(self, image):
        if self.name == self.NONE or self.strength == 0:
            return image
        return load_look(self.name).apply(image, self.strength / 100)
