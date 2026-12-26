"""The edit steps.

Each step is a small frozen dataclass holding its settings plus an `apply` that
maps a float32 linear RGB image to a new one. To add a feature, write a step and
put it in `edits.PIPELINE`; saving, batch and export pick it up from there.

`apply` never modifies its input. `per_pixel` says that each output pixel depends only on
the same input pixel, which lets the image be processed in small pieces.
"""

import math
from dataclasses import dataclass, replace
from typing import ClassVar

import cv2
import numpy as np

from .looks import LUMA, available_looks, load_look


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
class Gnd:
    """A graduated neutral density filter: darkens one side of a line.

    The line passes through (x, y), given as fractions of the rotated photo. At angle
    0 it is level and darkens above; positive angles turn it clockwise. `softness` is
    the width of the transition as a percentage of the photo's shorter side, so 0 is
    a hard split.
    """

    key: ClassVar[str] = "gnd"
    per_pixel: ClassVar[bool] = False
    MAX_STOPS: ClassVar[float] = 5.0
    stops: float = 0.0
    x: float = 0.5
    y: float = 0.5
    angle: float = 0.0
    softness: float = 30.0

    def __post_init__(self):
        angle = _number(self.angle, -math.inf, math.inf, "Filter angle")
        for name, value in (
            ("stops", _number(self.stops, 0, self.MAX_STOPS, "Filter strength")),
            ("x", _number(self.x, 0, 1, "Filter position")),
            ("y", _number(self.y, 0, 1, "Filter position")),
            ("angle", 180 - (180 - angle) % 360),  # into -180 < angle <= 180
            ("softness", _number(self.softness, 0, 100, "Filter softness")),
        ):
            object.__setattr__(self, name, value)

    def turned(self, direction) -> "Gnd":
        """The same filter after the photo makes a quarter turn (1 = clockwise)."""
        if self.stops == 0:
            return self  # not in use, so it should still start out level
        x, y = (1 - self.y, self.x) if direction == 1 else (self.y, 1 - self.x)
        return replace(self, x=x, y=y, angle=self.angle + 90 * direction)

    def apply(self, image):
        if self.stops == 0:
            return image
        height, width = image.shape[:2]
        theta = math.radians(self.angle)
        # Distance from the line, positive on the dark side, in transition widths.
        band = max(self.softness / 100 * min(width, height), 1.0)
        across = (np.arange(width, dtype=np.float32) + 0.5 - self.x * width) * (math.sin(theta) / band)
        down = (np.arange(height, dtype=np.float32) + 0.5 - self.y * height) * (math.cos(theta) / band)
        t = np.clip(across[None, :] - down[:, None] + 0.5, 0, 1).astype(np.float32)
        t = t * t * (3 - 2 * t)
        return image * np.exp2(np.float32(-self.stops) * t)[..., None]


@dataclass(frozen=True)
class HighlightsShadows:
    """Brighten or darken the bright and the dark regions separately, in EV.

    The full amount applies at sensor white and in the deepest shadows, and fades to
    nothing at the middle tones.

    Each pixel is adjusted by the brightness of its surroundings, not its own, so
    local contrast survives. The surroundings come from a guided filter, which stops
    at strong edges and so avoids halos.
    """

    key: ClassVar[str] = "highlights_shadows"
    per_pixel: ClassVar[bool] = False
    HIGHLIGHTS_RANGE: ClassVar[tuple] = (-3.0, 0.5)
    SHADOWS_RANGE: ClassVar[tuple] = (-1.0, 2.0)
    # Regions in stops relative to sensor white. The standard tone curve shows -4 as a
    # mid grey. At the ends of the ranges the change stays under one stop per stop of
    # brightness, so tones never swap order.
    MIDDLE: ClassVar[float] = -4.0
    BRIGHT: ClassVar[float] = 0.0
    DARK: ClassVar[float] = -8.0
    highlights: float = 0.0
    shadows: float = 0.0

    def __post_init__(self):
        for name, limits in (("highlights", self.HIGHLIGHTS_RANGE), ("shadows", self.SHADOWS_RANGE)):
            value = _number(getattr(self, name), *limits, name.capitalize())
            object.__setattr__(self, name, value)

    def apply(self, image):
        if self.highlights == 0 and self.shadows == 0:
            return image
        around = surrounding_stops(image)
        bright = _eased_ramp((around - self.MIDDLE) / (self.BRIGHT - self.MIDDLE))
        dark = _smoothstep((around - self.MIDDLE) / (self.DARK - self.MIDDLE))
        change = bright * np.float32(self.highlights) + dark * np.float32(self.shadows)
        return image * np.exp2(change)[..., None]


def _smoothstep(t):
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)


def _eased_ramp(t, ease=0.15):
    """A straight 0 to 1 ramp with rounded ends. Its steepest slope is 1 / (1 - ease),
    against 1.5 for `_smoothstep`."""
    t = np.clip(t, 0, 1)
    start = np.minimum(t, ease)
    end = np.maximum(t - (1 - ease), 0)
    return (t - start + (start * start - end * end) / (2 * ease)) / (1 - ease)


def _stops(image):
    luminance = cv2.transform(image, LUMA)
    return cv2.log(np.maximum(luminance, 2.0**-14)) * np.float32(1 / math.log(2))


def surrounding_stops(image):
    """Brightness around each pixel in stops, smooth except across strong edges.

    A guided filter whose coefficients are computed on a small copy, so the preview
    and the full-size photo get the same result.
    """
    height, width = image.shape[:2]
    scale = min(1, 600 / max(height, width))
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    small = _stops(cv2.resize(image, size, interpolation=cv2.INTER_AREA))
    radius = max(size) // 25

    def blur(channel):
        return cv2.blur(channel, (2 * radius + 1, 2 * radius + 1))

    mean = blur(small)
    variance = np.maximum(blur(small * small) - mean * mean, 0)
    slope = variance / (variance + np.float32(1.0))  # edges under about 1 stop are smoothed
    slope, offset = blur(slope), blur(mean - slope * mean)
    full = (width, height)
    return (
        cv2.resize(slope, full, interpolation=cv2.INTER_LINEAR) * _stops(image)
        + cv2.resize(offset, full, interpolation=cv2.INTER_LINEAR)
    )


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


@dataclass(frozen=True)
class Resize:
    """Shrink the finished photo so its longer side has `long_edge` pixels.

    0 keeps full size, and photos are never enlarged.
    """

    key: ClassVar[str] = "resize"
    long_edge: int = 0

    def __post_init__(self):
        edge = int(_number(self.long_edge, 0, 100_000, "Export size"))
        object.__setattr__(self, "long_edge", max(edge, 16) if edge else 0)

    def output_size(self, width, height):
        if self.long_edge == 0 or self.long_edge >= max(width, height):
            return width, height
        scale = self.long_edge / max(width, height)
        return max(1, round(width * scale)), max(1, round(height * scale))

    def apply(self, image):
        height, width = image.shape[:2]
        size = self.output_size(width, height)
        return image if size == (width, height) else cv2.resize(image, size, interpolation=cv2.INTER_AREA)


@dataclass(frozen=True)
class Sharpen:
    """Unsharp mask on the brightness of the finished photo, at its final size.

    `amount` is a percentage and `radius` the blur in output pixels. `masking` keeps
    smooth areas, and so their noise, unsharpened: 0 sharpens everything, 100 only the
    strongest edges.
    """

    key: ClassVar[str] = "sharpen"
    MAX_AMOUNT: ClassVar[float] = 200.0
    RADIUS_RANGE: ClassVar[tuple] = (0.3, 5.0)
    amount: float = 0.0
    radius: float = 1.0
    masking: float = 30.0

    def __post_init__(self):
        for name, value in (
            ("amount", _number(self.amount, 0, self.MAX_AMOUNT, "Sharpening amount")),
            ("radius", _number(self.radius, *self.RADIUS_RANGE, "Sharpening radius")),
            ("masking", _number(self.masking, 0, 100, "Sharpening mask")),
        ):
            object.__setattr__(self, name, value)

    def apply(self, image, scale=1.0):
        """`image` is sRGB-encoded, 0..1. `scale` is its size relative to the output."""
        radius = self.radius * scale
        if self.amount == 0 or radius < 0.15:
            return image
        light = cv2.transform(image, SRGB_LIGHT)
        detail = light - cv2.GaussianBlur(light, (0, 0), radius)
        detail *= np.float32(self.amount / 100)
        if self.masking:
            detail *= edge_mask(light, self.masking)
        return np.clip(image + detail[..., None], 0, 1)


SRGB_LIGHT = np.float32([[0.299, 0.587, 0.114]])


def edge_mask(light, masking):
    """1 on edges, 0 in smooth areas. `masking` sets how steep an edge must be."""
    smooth = cv2.GaussianBlur(light, (0, 0), 1.0)
    steepness = cv2.magnitude(
        cv2.Sobel(smooth, cv2.CV_32F, 1, 0, scale=1 / 8), cv2.Sobel(smooth, cv2.CV_32F, 0, 1, scale=1 / 8)
    )
    limit = 0.1 * (masking / 100) ** 2  # brightness change per pixel
    # Widened a little, so that the mask covers the whole edge and not just its middle.
    mask = cv2.dilate(_smoothstep(steepness / limit - 0.5), np.ones((3, 3), np.uint8))
    return cv2.GaussianBlur(mask, (0, 0), 1.0)
