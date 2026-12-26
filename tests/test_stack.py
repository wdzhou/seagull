from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL.TiffImagePlugin import IFDRational

from seagull.core import stack
from seagull.core.edits import Edits
from seagull.core.focus import FocusArea
from seagull.core.metadata import Metadata
from seagull.core.output import export
from seagull.core.raw import Photo, RawError, bare_name
from seagull.core.sidecar import load_edits
from seagull.core.stack import StackError, align, create_stack, load_photo, merge

H, W = 1200, 1800
NOISE = 0.004


def texture(seed=0):
    rng = np.random.default_rng(seed)
    layers = [cv2.GaussianBlur(rng.normal(size=(H + 200, W + 200)).astype(np.float32), (0, 0), s) * s
              for s in (2, 5, 15)]
    out = sum(layers)
    return np.clip(0.06 + 0.02 * out / out.std(), 0.005, 1).astype(np.float32)


def turn(tilt_x, tilt_y, roll, focal=4500):
    """Picture motion for a camera turned by these angles in degrees."""
    k = np.array([[focal, 0, W / 2], [0, focal, H / 2], [0, 0, 1.0]])
    return k @ cv2.Rodrigues(np.radians([tilt_x, tilt_y, roll]))[0] @ np.linalg.inv(k)


class Burst:
    """Stands in for raw files: one scene seen by a slightly turning camera."""

    turns = [(0, 0, 0), (0.05, -0.12, 0.03), (-0.1, 0.08, -0.05), (0.13, 0.15, 0.08)]

    def __init__(self, monkeypatch, folder):
        self.scene = texture()
        self.paths = [folder / f"A{i}.NEF" for i in range(4)]
        self.exif = {p.name: {0x829A: IFDRational(1, 40), 0x8827: 800, 0x9204: IFDRational(-3, 1)}
                     for p in self.paths}
        self.objects = False
        monkeypatch.setattr(stack, "decode", self.decode)
        monkeypatch.setattr(stack, "load_raw", self.load)
        monkeypatch.setattr(stack, "read_metadata", self.metadata)

    def decode(self, path, half_size=False):
        i = int(Path(path).stem[1])
        shift = np.array([[1, 0, 100], [0, 1, 100], [0, 0, 1.0]])
        light = cv2.warpPerspective(self.scene, shift @ np.linalg.inv(turn(*self.turns[i])), (W, H),
                                    flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP)
        image = np.dstack([light] * 3)
        if self.objects:
            image[500:620, 300 + 300 * i:420 + 300 * i] = 0.4
        image += np.random.default_rng(i).normal(0, NOISE, image.shape).astype(np.float32)
        image = np.clip(image, 0, 1)
        return cv2.resize(image, (W // 2, H // 2), interpolation=cv2.INTER_AREA) if half_size else image

    def metadata(self, path):
        return Metadata({0x0110: "NIKON D500"}, self.exif[Path(path).name])

    def load(self, path):
        return Photo(path, self.decode(path), self.metadata(path), (FocusArea(0.5, 0.5, 0.1, 0.1),))


@pytest.fixture
def burst(monkeypatch, tmp_path):
    return Burst(monkeypatch, tmp_path)


def test_alignment_is_accurate_to_a_tenth_of_a_pixel(burst):
    a, b = (cv2.transform(burst.decode(p, True), np.float32([[0.25, 0.5, 0.25]])) for p in burst.paths[2:])
    motion = align(a, b)
    half = np.array([[2, 0, 0.5], [0, 2, 0.5], [0, 0, 1.0]])
    found = half @ motion @ np.linalg.inv(half)
    truth = turn(*burst.turns[3]) @ np.linalg.inv(turn(*burst.turns[2]))
    points = np.array([[x, y, 1.0] for x in (50, 900, 1750) for y in (50, 600, 1150)])
    place = lambda m: (points @ m.T)[:, :2] / (points @ m.T)[:, 2:]
    assert np.hypot(*(place(found) - place(truth)).T).max() < 0.1


def test_stacking_cuts_noise_and_keeps_detail(burst):
    photo, left_out = merge(burst.paths)
    assert photo.frames == 4 and left_out == ()
    index = burst.paths.index(photo.path)
    clean = burst.scene
    shift = np.array([[1, 0, 100], [0, 1, 100], [0, 0, 1.0]])
    truth = cv2.warpPerspective(clean, shift @ np.linalg.inv(turn(*burst.turns[index])), (W, H),
                                flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP)
    error = (photo.pixels[..., 1] - truth)[60:-60, 60:-60]
    assert error.std() < 0.6 * NOISE  # half would be perfect for four frames
    assert np.isfinite(photo.pixels).all()


def test_moving_things_leave_no_ghosts(burst):
    burst.objects = True
    photo, _ = merge(burst.paths)
    own = 300 + 300 * burst.paths.index(photo.path)
    for i in range(4):
        x = 300 + 300 * i
        level = np.median(photo.pixels[520:600, x + 20:x + 100, 1])
        assert level > 0.35 if x == own else level < 0.12


def test_frames_of_another_scene_are_left_out(burst, monkeypatch):
    original = burst.decode

    def decode(path, half_size=False):
        if path == burst.paths[3]:
            other = np.dstack([texture(5)[100:-100, 100:-100] * 1.0] * 3)
            other[::40] *= 3  # looks sharpest, but must not become the reference
            return cv2.resize(other, (W // 2, H // 2), interpolation=cv2.INTER_AREA) if half_size else other
        return original(path, half_size)

    monkeypatch.setattr(stack, "decode", decode)
    photo, left_out = merge(burst.paths)
    assert left_out == ("A3.NEF",) and photo.frames == 3


def test_only_one_burst_is_accepted(burst):
    with pytest.raises(StackError, match="at least two"):
        merge(burst.paths[:1])
    burst.exif["A2.NEF"] = {**burst.exif["A2.NEF"], 0x829A: IFDRational(1, 6)}
    with pytest.raises(StackError, match="A2.NEF has a different shutter speed"):
        merge(burst.paths)


def test_saved_stack_opens_like_a_photo(burst, tmp_path):
    result = create_stack(burst.paths)
    assert result.path.name == "A0-A3.seagull.tif" and result.used == 4
    photo = load_photo(result.path)
    assert photo.pixels.shape == (H, W, 3) and photo.frames == 4
    assert photo.metadata == burst.metadata(burst.paths[0])
    assert photo.metadata.summary == "NIKON D500  ·  1/40 s  ·  ISO 800"
    assert photo.focus == (FocusArea(0.5, 0.5, 0.1, 0.1),)
    assert load_edits(result.path).exposure.ev == 3  # undoes the camera's -3 EV
    again = create_stack(burst.paths)
    assert again.path.name == "A0-A3 (2).seagull.tif"
    assert bare_name(result.path) == "A0-A3"
    export(photo, Edits(), tmp_path / "out.jpg")
    with pytest.raises(ValueError):
        export(photo, Edits(), result.path)
    assert not list(tmp_path.glob(".*part"))


def test_other_tiffs_are_not_stacks(tmp_path):
    (tmp_path / "x.seagull.tif").write_bytes(b"II*\0junk")
    for name in ("x.seagull.tif", "absent.seagull.tif"):
        with pytest.raises(RawError):
            load_photo(tmp_path / name)
