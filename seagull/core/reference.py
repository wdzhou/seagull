"""Suggest sharpening by comparing a photo with a reference picture.

Sharpening shows at edges: they get narrower, and thin bright and dark lines appear
beside them. So the average cross-section of the clear edges in the reference is
measured, and then the radius and amount that bring the photo's own edges closest to it
are looked up. Everything runs on this computer.

The result reproduces the look. It cannot tell what the reference's author really did,
and similar pairs of radius and amount can look the same.
"""

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .steps import SRGB_LIGHT, Sharpen

_REACH = 12
_AT = np.arange(-_REACH, _REACH + 0.01, 0.25)  # positions across an edge, in pixels
_CORE = np.abs(_AT) <= 4
_RADII = np.round(np.concatenate([np.arange(0.4, 2.0, 0.1), np.arange(2.0, 2.51, 0.25)]), 2)
_AMOUNTS = np.arange(0, 101, 5)  # more leaves ugly halos instead of a crisp photo
_MAX_EDGES = 20000
_MIN_EDGES = 40
_BLOCK = 64


class MatchError(Exception):
    """The pictures do not allow a suggestion."""


@dataclass(frozen=True)
class Suggestion:
    sharpen: Sharpen
    already_sharper: bool  # the photo is as crisp as the reference without sharpening
    limited: bool  # the reference is crisper than sharpening can sensibly make the photo


def load_picture(path) -> np.ndarray:
    """Read any common picture file as 8-bit RGB."""
    try:
        data = np.fromfile(str(path), np.uint8)
        picture = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
    except (OSError, cv2.error) as exc:
        raise MatchError(f"Cannot read {Path(path).name}: {exc}") from exc
    if picture is None:
        raise MatchError(f"Cannot read {Path(path).name} as a picture")
    return cv2.cvtColor(picture, cv2.COLOR_BGR2RGB)


def suggest(photo, reference) -> Suggestion:
    """Settings that make `photo`, an unsharpened 8-bit sRGB rendering at its final size,
    look as sharp as the 8-bit `reference`."""
    photo, reference = _light(photo), _light(reference)
    ours, theirs = _Edges(photo), _Edges(reference)
    contrast = next((c for c in (0.24, 0.12) if min(ours.count(c), theirs.count(c)) >= _MIN_EDGES), None)
    if contrast is None:
        which = "reference picture" if theirs.count(0.12) < _MIN_EDGES else "photo"
        raise MatchError(f"The {which} has too few clear, sharp edges to compare")
    ours.keep_sharpest(contrast)
    theirs.keep_sharpest(contrast)
    target = theirs.profile()

    best, amount, radius = _distance(ours.profile(), target), 0, Sharpen.radius
    for r in _RADII:
        detail = ours.sample(photo - cv2.GaussianBlur(photo, (0, 0), float(r)))
        for a in _AMOUNTS[1:]:
            distance = _distance(ours.profile(detail * np.float32(a / 100)), target)
            if distance < best:
                best, amount, radius = distance, int(a), float(r)
    if amount == 0:
        return Suggestion(Sharpen(), True, False)
    return Suggestion(Sharpen(amount, radius, _masking(photo, reference, amount, radius)), False,
                      amount == _AMOUNTS[-1])


def _light(picture):
    return cv2.transform(picture.astype(np.float32) / 255, SRGB_LIGHT)


def _distance(a, b):
    return float(np.sqrt(np.mean((a - b)[_CORE] ** 2)))


class _Edges:
    """Clear edges of a picture, each with a level area on both sides."""

    def __init__(self, light):
        height, width = light.shape
        smooth = cv2.GaussianBlur(light, (0, 0), 1.2)
        gx = cv2.Sobel(smooth, cv2.CV_32F, 1, 0, scale=1 / 8)
        gy = cv2.Sobel(smooth, cv2.CV_32F, 0, 1, scale=1 / 8)
        steep = cv2.magnitude(gx, gy)
        border = _REACH + 3
        inside = np.zeros_like(steep, bool)
        inside[border:-border, border:-border] = True
        ys, xs = np.nonzero((steep > 0.012) & inside)
        # Direction across the edge, towards the bright side; keep only the ridge.
        nx, ny = gx[ys, xs] / steep[ys, xs], gy[ys, xs] / steep[ys, xs]
        ridge = np.ones(len(xs), bool)
        for side in (-1, 1):
            ridge &= steep[ys, xs] >= _pick(steep, xs + side * nx, ys + side * ny)
        chosen = np.nonzero(ridge)[0]
        if len(chosen) > _MAX_EDGES:
            chosen = np.random.default_rng(0).choice(chosen, _MAX_EDGES, replace=False)
        self.x, self.y, self.nx, self.ny = (v[chosen] for v in (xs, ys, nx, ny))
        self.centre = np.zeros(len(chosen))
        lines = self.sample(light)

        dark, bright = lines[:, (_AT >= -11) & (_AT <= -6)], lines[:, (_AT >= 6) & (_AT <= 11)]
        low, high = np.median(dark, 1), np.median(bright, 1)
        contrast = high - low
        level = np.maximum(0.2 * contrast, 0.008)
        good = (contrast > 0.1) & (np.ptp(dark, 1) < level) & (np.ptp(bright, 1) < level)
        # Move each line so that it crosses half height at 0.
        relative = (lines - low[:, None]) / np.maximum(contrast, 1e-6)[:, None]
        rising = (relative[:, :-1] < 0.5) & (relative[:, 1:] >= 0.5)
        nearest = np.argmin(np.where(rising, np.abs(_AT[:-1]), 99), axis=1)
        rows = np.arange(len(lines))
        before, after = relative[rows, nearest], relative[rows, nearest + 1]
        with np.errstate(divide="ignore", invalid="ignore"):
            self.centre = _AT[nearest] + 0.25 * (0.5 - before) / (after - before)
        good &= rising.any(1) & (np.abs(self.centre) < 2)
        self.low, self.contrast = low, contrast
        self._keep(good)
        self.lines = self.sample(light)

    def _keep(self, which):
        for name in ("x", "y", "nx", "ny", "centre", "low", "contrast"):
            setattr(self, name, getattr(self, name)[which])

    def sample(self, image):
        at = _AT[None, :] + self.centre[:, None]
        return _pick(image, self.x[:, None] + self.nx[:, None] * at, self.y[:, None] + self.ny[:, None] * at)

    def count(self, contrast):
        return int((self.contrast >= contrast).sum())

    def keep_sharpest(self, contrast):
        """Keep the sharpest third, so out-of-focus parts of either picture do not count."""
        slope = np.where(
            self.contrast >= contrast, (self.lines[:, 50] - self.lines[:, 46]) / self.contrast, -np.inf
        )
        order = np.argsort(-slope)[:min(max(self.count(contrast) // 3, _MIN_EDGES // 2), 1500)]
        self._keep(order)
        self.lines = self.lines[order]

    def profile(self, added=0):
        """The typical edge from 0 (dark side) to 1, after adding sharpening."""
        lines = np.clip(self.lines + added, 0, 1)
        return np.median((lines - self.low[:, None]) / self.contrast[:, None], axis=0)


def _pick(image, x, y):
    """Image values between pixels."""
    shape = np.shape(x)
    x, y = np.ravel(x).astype(np.float32), np.ravel(y).astype(np.float32)
    padding = -len(x) % 1000  # OpenCV limits how long one row may be
    x, y = (np.pad(v, (0, padding)).reshape(-1, 1000) for v in (x, y))
    out = [cv2.remap(image, x[i:i + 30000], y[i:i + 30000], cv2.INTER_CUBIC) for i in range(0, len(x), 30000)]
    return np.concatenate(out).ravel()[:int(np.prod(shape))].reshape(shape) if out else np.zeros(shape, np.float32)


def _grain(block):
    return float((block - cv2.GaussianBlur(block, (0, 0), 0.7)).std())


def _smooth_blocks(light):
    height, width = light.shape
    blocks = [
        light[y:y + _BLOCK, x:x + _BLOCK]
        for y in range(0, height - _BLOCK + 1, _BLOCK) for x in range(0, width - _BLOCK + 1, _BLOCK)
    ]
    blocks.sort(key=_grain)
    return blocks[len(blocks) // 10:max(len(blocks) * 4 // 10, 1)]


def _masking(photo, reference, amount, radius):
    """The weakest mask that leaves smooth areas no grainier than the reference, or than
    they already were."""
    blocks = _smooth_blocks(photo)
    if not blocks:
        return Sharpen.masking
    grain = lambda parts: float(np.median([_grain(b) for b in parts]))
    allowed = max(grain(_smooth_blocks(reference) or blocks), grain(blocks) * 1.05)
    step = max(1, len(blocks) // 40)
    blocks = blocks[::step]
    for masking in range(0, 80, 5):
        sharpen = Sharpen(amount, radius, masking)
        if grain([sharpen.apply(cv2.merge([b] * 3))[..., 0] for b in blocks]) <= allowed:
            return masking
    return 80
