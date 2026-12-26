"""Combine a burst of equally exposed raw photos into one with less noise.

1. The sharpest frame becomes the reference.
2. Every other frame is aligned to it: a rough shift for the whole frame, then the
   exact shift of small detailed sections spread over the picture, then the
   perspective change (homography) that fits those shifts, ignoring sections that
   disagree, for example because something moved there.
3. The aligned frames are averaged as linear light. Where a frame differs from the
   reference by more than its noise explains, it is left out, so moving things do not
   leave ghosts.

The result is saved beside the photos as `<first>-<last>.seagull.tif`: 16-bit linear
Rec.2020, which only Seagull is meant to open.
"""

import json
import os
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import rawpy
import tifffile
from PIL.TiffImagePlugin import IFDRational

from .edits import Edits
from .focus import FocusArea
from .metadata import Metadata, read_metadata
from .raw import STACK_SUFFIX, Photo, RawError, decode, is_stack, load_raw
from .sidecar import save_edits, sidecar_path

_SECTION = 128  # pixels of the half-size picture
_GRID = (6, 4)  # cells along the longer and the shorter side
_PER_CELL = 2
_MAX_MISS = 0.5  # half-size pixels a section may be off and still count
_EXPOSURE_TAGS = {0x829A: "shutter speed", 0x829D: "aperture", 0x8827: "ISO"}
_BIAS_TAG = 0x9204
_MODEL_TAG = 0x0110


class StackError(Exception):
    """The photos cannot be combined."""


@dataclass(frozen=True)
class Result:
    path: Path
    used: int
    left_out: tuple[str, ...]  # names of frames that could not be aligned


def create_stack(paths, progress=lambda text: None) -> Result:
    """Combine raw photos and save the result beside the first one."""
    paths = sorted({Path(p) for p in paths})
    photo, left_out = merge(paths, progress)
    progress("Saving the stack…")
    used = photo.frames
    target = _free_name(paths[0].with_name(f"{paths[0].stem}-{paths[-1].stem}{STACK_SUFFIX}"))
    save_stack(photo, target)
    # A burst shot darker on purpose opens at the brightness the camera metered.
    bias = float(photo.metadata.exif.get(_BIAS_TAG, 0) or 0)
    if bias < 0 and not sidecar_path(target).exists():
        save_edits(target, Edits().change("exposure", ev=-bias))
    return Result(target, used, left_out)


def merge(paths, progress=lambda text: None):
    """Returns the combined photo and the names of frames that were left out."""
    if len(paths) < 2:
        raise StackError("Choose at least two raw photos to stack")
    _check_same_settings(paths)

    halves = []
    for number, path in enumerate(paths, 1):
        progress(f"Measuring frame {number} of {len(paths)}…")
        halves.append(_half_size(path))
        if halves[-1].shape != halves[0].shape:
            raise StackError(f"{path.name} has a different size from {paths[0].name}")
    fine = [_detail(half) for half in halves]
    sharpness = [f.std() / max(h.mean(), 1e-6) for f, h in zip(fine, halves)]
    best, motions = 0, {}
    # The sharpest frame that most others can be aligned to: a stray photo of
    # something else must not become the reference.
    for candidate in np.argsort(sharpness)[::-1][:3]:
        found = {
            index: motion for index in range(len(paths)) if index != candidate
            and (motion := align(halves[candidate], halves[index], fine[candidate], fine[index])) is not None
        }
        if len(found) > len(motions):
            best, motions = int(candidate), found
        if len(motions) >= (len(paths) - 1) / 2:
            break
    if not motions:
        raise StackError("These photos do not show the same scene closely enough to align")
    left_out = [path.name for index, path in enumerate(paths) if index != best and index not in motions]
    gains = [float(np.clip(np.median(halves[best]) / max(np.median(h), 1e-6), 0.8, 1.25)) for h in halves]
    del halves, fine

    progress(f"Combining frame 1 of {len(motions) + 1}…")
    reference = load_raw(paths[best])
    height, width = reference.pixels.shape[:2]
    small = _shrink(reference.pixels)
    total = reference.pixels.copy()
    weight = np.ones((height, width), np.float32)
    to_full = np.array([[2, 0, 0.5], [0, 2, 0.5], [0, 0, 1.0]])
    for number, (index, motion) in enumerate(motions.items(), 2):
        progress(f"Combining frame {number} of {len(motions) + 1}…")
        frame = decode(paths[index])
        frame *= gains[index]
        motion = to_full @ motion @ np.linalg.inv(to_full)
        warp = dict(M=motion, dsize=(width, height))
        frame = cv2.warpPerspective(frame, flags=cv2.INTER_LANCZOS4 | cv2.WARP_INVERSE_MAP, **warp)
        inside = cv2.warpPerspective(
            np.ones((height, width), np.uint8), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP, **warp
        )
        # Pixels near the frame's border mix in emptiness while it is turned.
        inside = cv2.erode(inside, np.ones((9, 9), np.uint8), borderValue=1)
        share = agreement(small, _shrink(frame), _shrink(inside.astype(np.float32)))
        share = cv2.resize(share, (width, height), interpolation=cv2.INTER_LINEAR) * inside
        frame *= share[..., None]
        total += frame
        weight += share
    total /= weight[..., None]
    np.clip(total, 0, 1, out=total)
    count = len(motions) + 1
    return Photo(reference.path, total, reference.metadata, reference.focus, count), tuple(left_out)


def _check_same_settings(paths):
    first = read_metadata(paths[0])
    for path in paths[1:]:
        other = read_metadata(path)
        if other.main.get(_MODEL_TAG) != first.main.get(_MODEL_TAG):
            raise StackError(f"{path.name} is from a different camera than {paths[0].name}")
        for tag, name in _EXPOSURE_TAGS.items():
            if other.exif.get(tag) != first.exif.get(tag):
                raise StackError(
                    f"{path.name} has a different {name} from {paths[0].name}. "
                    "Choose only the frames of one burst."
                )


def _half_size(path):
    """Brightness at half size, in the same orientation as the decoded photo."""
    return cv2.transform(decode(path, half_size=True), np.float32([[0.25, 0.5, 0.25]]))


# --- alignment ------------------------------------------------------------


def _detail(image, low=1.0, high=6.0):
    """Keep structure between fine noise and large-scale shading."""
    return cv2.GaussianBlur(image, (0, 0), low) - cv2.GaussianBlur(image, (0, 0), high)


def align(reference, other, reference_detail=None, other_detail=None):
    """The 3 x 3 matrix that takes reference positions to positions in `other`, or None."""
    a = _detail(reference) if reference_detail is None else reference_detail
    b = _detail(other) if other_detail is None else other_detail
    dx, dy = _rough_shift(reference, other)
    height, width = a.shape
    if abs(dx) > width / 3 or abs(dy) > height / 3:
        return None
    here, there = [], []
    for x, y in _sections(a):
        match = _match(a[y:y + _SECTION, x:x + _SECTION], b, x + dx, y + dy)
        if match is not None:
            here.append((x, y))
            there.append(match)
    if len(here) < 6:
        return None
    here, there = np.array(here, np.float64), np.array(there)  # corners: the offset is the same
    middle = (_SECTION - 1) / 2
    here, there = here + middle, there + middle
    motion, good = cv2.findHomography(here, there, cv2.RANSAC, _MAX_MISS)
    if motion is not None and _well_spread(here[good.ravel() > 0], width, height):
        return motion if _plausible(motion, width, height) else None
    # Too few good sections for a perspective change: allow only shift, turn and scale.
    simple, good = cv2.estimateAffinePartial2D(here, there, ransacReprojThreshold=2 * _MAX_MISS)
    if simple is None or good.sum() < max(6, len(here) * 0.3):
        return None
    motion = np.vstack([simple, [0, 0, 1]])
    return motion if _plausible(motion, width, height) else None


def _well_spread(points, width, height):
    if len(points) < 12:
        return False
    span = np.ptp(points, axis=0)
    return span[0] > width / 2 and span[1] > height / 2


def _plausible(motion, width, height):
    """Corners must stay near their places, as they do in a burst."""
    corners = np.array([[0, 0, 1], [width, 0, 1], [0, height, 1], [width, height, 1.0]])
    moved = corners @ motion.T
    if (moved[:, 2] <= 0).any():
        return False
    moved = moved[:, :2] / moved[:, 2:] - corners[:, :2]
    spread = np.ptp(moved, axis=0).max()
    return np.abs(moved).max() < max(width, height) / 2.5 and spread < max(width, height) / 5


def _rough_shift(a, b):
    small = [
        _detail(cv2.resize(i, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)) for i in (a, b)
    ]
    window = cv2.createHanningWindow(small[0].shape[::-1], cv2.CV_32F)
    (dx, dy), _ = cv2.phaseCorrelate(small[0] * window, small[1] * window)
    return dx * 4, dy * 4


def _sections(detail):
    """Corners of the most detailed sections in each cell of a grid over the picture."""
    height, width = detail.shape
    gx, gy = cv2.Sobel(detail, cv2.CV_32F, 1, 0), cv2.Sobel(detail, cv2.CV_32F, 0, 1)
    size = (_SECTION, _SECTION)
    xx, yy, xy = (
        cv2.boxFilter(p, cv2.CV_64F, size, anchor=(0, 0)) for p in (gx * gx, gy * gy, gx * gy)
    )
    # Detail in every direction: the smaller eigenvalue, as edges alone can slide.
    strength = (xx + yy) / 2 - np.sqrt(((xx - yy) / 2) ** 2 + xy * xy)
    columns, rows = _GRID if width >= height else _GRID[::-1]
    step = _SECTION // 2
    cells = {}
    for y in range(0, height - _SECTION + 1, step):
        for x in range(0, width - _SECTION + 1, step):
            cell = ((x + step) * columns // width, (y + step) * rows // height)
            cells.setdefault(cell, []).append((strength[y, x], x, y))
    return [(x, y) for found in cells.values() for _, x, y in sorted(found, reverse=True)[:_PER_CELL]]


def _match(section, picture, x, y):
    """Where the section is in `picture`, near corner (x, y), to a fraction of a pixel."""
    window = cv2.createHanningWindow((_SECTION, _SECTION), cv2.CV_32F)
    height, width = picture.shape

    def cut():
        return cv2.warpAffine(
            picture, np.float32([[1, 0, x], [0, 1, y]]), (_SECTION, _SECTION),
            flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REFLECT,
        )

    def within():
        return -_SECTION / 8 <= x <= width - _SECTION * 7 / 8 and -_SECTION / 8 <= y <= height - _SECTION * 7 / 8

    if not within():
        return None
    (dx, dy), _ = cv2.phaseCorrelate(section * window, cut() * window)
    if np.hypot(dx, dy) > _SECTION / 3:
        return None
    x, y = x + dx, y + dy
    # Least squares on the pixels themselves (Lucas-Kanade).
    gx = cv2.Sobel(section, cv2.CV_32F, 1, 0, scale=1 / 8) * window
    gy = cv2.Sobel(section, cv2.CV_32F, 0, 1, scale=1 / 8) * window
    normal = np.array([[(gx * gx).sum(), (gx * gy).sum()], [(gx * gy).sum(), (gy * gy).sum()]], np.float64)
    if np.linalg.det(normal) <= 1e-12 * np.trace(normal) ** 2:
        return None
    for _ in range(6):
        miss = (section - cut()) * window
        step = np.linalg.solve(normal, [(gx * miss).sum(), (gy * miss).sum()])
        x, y = x + step[0], y + step[1]
        if np.hypot(*step) < 0.005:
            break
    if not within():
        return None
    a, b = section * window, cut() * window
    alike = (a * b).sum() / max(np.sqrt((a * a).sum() * (b * b).sum()), 1e-12)
    return (x, y) if alike > 0.3 else None


# --- leaving out what moved -----------------------------------------------


def _shrink(image):
    """A quarter-size copy, slightly blurred, in which noise is low."""
    height, width = image.shape[:2]
    small = cv2.resize(image, (width // 4, height // 4), interpolation=cv2.INTER_AREA)
    return cv2.GaussianBlur(small, (0, 0), 1.0)


def agreement(reference, frame, inside):
    """How far to trust each pixel of a frame, 0 to 1, from quarter-size copies."""
    usable = inside > 0.99
    share = np.ones(inside.shape, np.float32)
    if usable.sum() < 1000:
        return share
    for channel in range(3):
        level, miss = reference[..., channel], np.abs(frame[..., channel] - reference[..., channel])
        # Typical difference at each brightness, which is mostly noise.
        steps = np.unique(np.quantile(level[usable], np.linspace(0, 1, 13)))
        middles, typical = [], []
        for low, high in zip(steps[:-1], steps[1:]):
            part = miss[usable & (level >= low) & (level <= high)]
            middles.append((low + high) / 2)
            typical.append(1.4826 * np.median(part))
        noise = np.interp(level, middles, typical).astype(np.float32)
        excess = np.maximum(miss / np.maximum(noise, 1e-5) - 3, 0) / 1.5
        share = np.minimum(share, np.exp(-excess * excess))
    return cv2.erode(share, np.ones((3, 3), np.uint8))  # also distrust the rim of what moved


# --- the saved stack ------------------------------------------------------


def _free_name(path: Path) -> Path:
    """The path, or the next free numbered one, so nothing is ever overwritten."""
    candidate, number = path, 2
    while candidate.exists() or sidecar_path(candidate).exists():
        candidate = path.with_name(path.name[:-len(STACK_SUFFIX)] + f" ({number}){STACK_SUFFIX}")
        number += 1
    return candidate


def save_stack(photo: Photo, path: Path) -> None:
    about = {
        "seagull_stack": 1,
        "frames": photo.frames,
        "main": _pack(photo.metadata.main),
        "exif": _pack(photo.metadata.exif),
        "focus": [[a.x, a.y, a.width, a.height] for a in photo.focus],
    }
    temp = path.with_name(f".{path.name}.part")
    try:
        tifffile.imwrite(
            temp, (photo.pixels * 65535 + 0.5).astype(np.uint16), photometric="rgb",
            metadata=None, software="Seagull", description=json.dumps(about),
        )
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def load_stack(path) -> Photo:
    path = Path(path)
    try:
        with tifffile.TiffFile(path) as tif:
            about = json.loads(tif.pages[0].description)
            if about["seagull_stack"] != 1:
                raise RawError(f"{path.name} was saved by a newer version of Seagull")
            pixels = tif.pages[0].asarray().astype(np.float32)
        pixels *= 1 / 65535
        metadata = Metadata(_unpack(about["main"]), _unpack(about["exif"]))
        focus = tuple(FocusArea(*area) for area in about["focus"])
        return Photo(path, pixels, metadata, focus, about["frames"])
    except (OSError, ValueError, KeyError, TypeError, IndexError, tifffile.TiffFileError) as exc:
        raise RawError(f"Cannot read {path.name} as a Seagull stack: {exc}") from exc


def load_photo(path) -> Photo:
    """Open a raw photo or a saved stack."""
    return load_stack(path) if is_stack(path) else load_raw(path)


def _pack(tags):
    def plain(value):
        if isinstance(value, IFDRational):
            return {"ratio": [int(value.numerator), int(value.denominator)]}
        if isinstance(value, tuple):
            return {"many": [plain(v) for v in value]}
        return value if isinstance(value, (int, float, str)) else str(value)

    return {str(tag): plain(value) for tag, value in tags.items()}


def _unpack(tags):
    def rich(value):
        if isinstance(value, dict):
            if "ratio" in value:
                return IFDRational(*value["ratio"])
            return tuple(rich(v) for v in value["many"])
        return value

    return {int(tag): rich(value) for tag, value in tags.items()}
