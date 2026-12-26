import cv2
import numpy as np
import pytest
import tifffile
from PIL import Image

from seagull.core.edits import Edits
from seagull.core.focus import FocusArea, _nikon, _sony, _turn
from seagull.core.looks import _CURVE_STEPS, available_looks, load_look, smooth_curve
from seagull.core.metadata import Metadata
from seagull.core.output import export, to_srgb
from seagull.core.raw import Photo, RawError, load_raw
from seagull.core.sidecar import SidecarError, load_edits, save_edits, sidecar_path
from seagull.core.steps import Exposure, Look, Rotate, Tone


def flat(value, height=40, width=60):
    return np.full((height, width, 3), value, np.float32)


def test_one_stop_doubles_the_light():
    assert np.allclose(Exposure(1).apply(flat(0.2)), 0.4)
    assert np.allclose(Exposure(-1).apply(flat(0.2)), 0.1)


def test_quarter_turns_are_clockwise_and_lossless():
    image = np.random.default_rng(0).random((4, 6, 3), np.float32)
    turned = Rotate(quarter_turns=1).apply(image)
    assert turned.shape == (6, 4, 3)
    assert np.array_equal(turned[0, -1], image[0, 0])  # top left moves to top right
    back = Rotate(quarter_turns=-1).apply(turned)
    assert np.array_equal(back, image)
    assert Rotate(quarter_turns=5).quarter_turns == 1


@pytest.mark.parametrize("angle", [-15, -3.35, -0.05, 0.05, 7.5, 15])
@pytest.mark.parametrize("shape", [(400, 600), (600, 400)])
def test_straighten_leaves_no_empty_corners_and_keeps_proportions(angle, shape):
    height, width = shape
    # x + iy position maps: any output pixel sampled outside the frame would be
    # clamped by the border and break the exact linear relation checked here.
    ys, xs = np.mgrid[0:height, 0:width].astype(np.float32)
    out = Rotate(angle=angle).apply(np.dstack([xs, ys, np.ones_like(xs)]))
    out_h, out_w = out.shape[:2]
    assert out_w / out_h == pytest.approx(width / height, rel=0.01)
    theta = np.radians(angle)
    oy, ox = np.mgrid[0:out_h, 0:out_w]
    dx, dy = ox - (out_w - 1) / 2, oy - (out_h - 1) / 2
    want_x = np.cos(theta) * dx + np.sin(theta) * dy + (width - 1) / 2
    want_y = -np.sin(theta) * dx + np.cos(theta) * dy + (height - 1) / 2
    assert want_x.min() >= -0.5 and want_x.max() <= width - 0.5
    assert want_y.min() >= -0.5 and want_y.max() <= height - 0.5
    inner = (slice(12, -12), slice(12, -12))
    assert np.abs(out[..., 0] - want_x)[inner].max() < 0.2
    assert np.abs(out[..., 1] - want_y)[inner].max() < 0.2


def test_positive_angle_turns_the_picture_clockwise():
    image = flat(0, 301, 301)
    cv2.line(image, (150, 150), (150, 0), (1, 1, 1), 3)  # points up
    out = Rotate(angle=10).apply(image)
    assert np.argmax(out[20, :, 0]) > out.shape[1] / 2  # now leans right


def test_angle_resolution_and_limits():
    assert Rotate(angle=1.23).angle == 1.25
    assert Rotate(angle=0.05).angle == 0.05
    assert Rotate(angle=40).angle == 15
    with pytest.raises(ValueError):
        Rotate(angle=float("nan"))


def test_tone_curve_keeps_black_and_white_and_never_reverses():
    ramp = np.linspace(0, 1, 1000, dtype=np.float32).reshape(1, -1, 1).repeat(3, 2)
    out = Tone().apply(ramp)[0, :, 0]
    assert out[0] == 0 and out[-1] == pytest.approx(1)
    assert (np.diff(out) >= 0).all()


def test_neutral_stays_neutral_in_srgb():
    out = to_srgb(flat(0.18))
    assert np.allclose(out, 0.4614, atol=1e-3)


def test_edits_round_trip_and_tolerate_missing_steps(tmp_path):
    photo = tmp_path / "A.NEF"
    assert load_edits(photo) == Edits()
    edits = Edits().change("exposure", ev=0.35).change("rotate", angle=-2.05, quarter_turns=3)
    save_edits(photo, edits)
    assert load_edits(photo) == edits
    assert Edits.from_dict({"exposure": {"ev": 1, "future": 2}}) == Edits(Exposure(1))
    assert [p.name for p in tmp_path.iterdir()] == ["A.NEF.seagull.json"]


@pytest.mark.parametrize(
    "text",
    ["{", "[]", '{"version": 99, "edits": {}}', '{"version": 1, "edits": {"exposure": {"ev": "x"}}}',
     '{"version": 1, "edits": []}', '{"version": 1, "edits": {"exposure": []}}'],
)
def test_unusable_sidecar_is_reported(tmp_path, text):
    photo = tmp_path / "A.NEF"
    sidecar_path(photo).write_text(text)
    with pytest.raises(SidecarError):
        load_edits(photo)


@pytest.fixture
def photo(tmp_path):
    metadata = Metadata({0x010F: "NIKON", 0x0110: "NIKON D500", 0x0132: "2024:01:02 03:04:05"},
                        {0x8827: 400})
    return Photo(tmp_path / "A.NEF", flat(0.18), metadata)


def test_export_jpeg(photo, tmp_path):
    path = export(photo, Edits().change("rotate", quarter_turns=1), tmp_path / "a.jpg")
    with Image.open(path) as image:
        assert image.format == "JPEG" and image.size == (40, 60)
        assert image.info["icc_profile"]
        assert image.getexif()[0x0110] == "NIKON D500"
        assert image.getexif().get_ifd(0x8769)[0x8827] == 400


def test_export_tiff_is_16_bit(photo, tmp_path):
    path = export(photo, Edits().change("tone", curve="linear"), tmp_path / "a.tif")
    with tifffile.TiffFile(path) as tif:
        tags = tif.pages[0].tags
        pixels = tif.asarray()
        assert tags["Model"].value == "NIKON D500"
        assert tags["DateTime"].value == "2024:01:02 03:04:05"
        assert 34675 in tags  # ICC profile
    assert pixels.dtype == np.uint16 and pixels.shape == (40, 60, 3)
    assert abs(int(pixels[0, 0, 0]) - 0.4614 * 65535) < 70


def test_export_refuses_raw_names_and_cleans_up(photo, tmp_path):
    with pytest.raises(ValueError):
        export(photo, Edits(), tmp_path / "A.NEF")
    with pytest.raises(OSError):
        export(photo, Edits(), tmp_path / "missing" / "a.jpg")
    assert list(tmp_path.iterdir()) == []


def test_bad_raw_file(tmp_path):
    bad = tmp_path / "bad.NEF"
    bad.write_bytes(b"not a photo")
    with pytest.raises(RawError):
        load_raw(bad)
    with pytest.raises(RawError):
        load_raw(tmp_path / "absent.NEF")


@pytest.mark.parametrize("turns", [0, 1, 2, 3])
@pytest.mark.parametrize("angle", [0, 10, -10])
def test_points_follow_the_picture_through_rotation(turns, angle):
    image = flat(0, 400, 600)
    cv2.circle(image, (400, 150), 6, (1, 1, 1), -1)
    rotate = Rotate(quarter_turns=turns, angle=angle)
    out = rotate.apply(image)
    height, width = out.shape[:2]
    assert rotate.output_size(600, 400) == (width, height)
    ys, xs = np.nonzero(out[..., 0] > 0.5)
    x, y = rotate.map_point(400.5 / 600, 150.5 / 400, 600, 400)
    assert x * width == pytest.approx(xs.mean() + 0.5, abs=1)
    assert y * height == pytest.approx(ys.mean() + 0.5, abs=1)


def nikon_info(schema=7, primary=0, in_focus=()):
    info = bytearray(84)
    info[:4], info[6], info[0x44] = b"0101", schema, primary
    for point in in_focus:
        info[0x30 + (point - 1) // 8] |= 1 << (point - 1) % 8
    return bytes(info)


def test_nikon_focus_points():
    def place(area):
        return round((area.x - 0.5) * 5600), round((area.y - 0.5) * 3728)

    read = lambda info: [place(a) for a in _nikon(info, "<", 5600, 3728)]
    assert read(nikon_info(primary=1)) == [(0, 0)]
    assert read(nikon_info(primary=70)) == [(1405, 425)]  # G14
    assert read(nikon_info(primary=1, in_focus=[5, 9])) == [(0, -850), (0, 850)]  # A9, I9
    assert read(nikon_info(primary=149)) == [(-2360, -780)]  # A1, outer row spacing
    assert read(nikon_info(schema=0, primary=1)) == []  # manual focus


def test_sony_focus_spot():
    def tags(mode, area, x=0, y=0):
        return {0x201B: (bytes([mode]), 0), 0x201C: (bytes([area]), 0),
                0x201D: (x.to_bytes(2, "little") + y.to_bytes(2, "little"), 0)}

    spot, = _sony(tags(6, 3, 160, 360), "<")
    assert (spot.x, spot.y) == (0.25, 0.75)
    assert _sony(tags(0, 3, 160, 360), "<") == ()  # manual focus
    assert _sony(tags(2, 0), "<") == ()  # wide area: spot unknown


def test_focus_area_follows_camera_orientation():
    area = FocusArea(0.25, 0.1, 0.02, 0.04)
    assert _turn(area, 0) == area
    assert _turn(area, 6) == FocusArea(0.9, 0.25, 0.04, 0.02)  # turned clockwise
    assert _turn(area, 5) == FocusArea(0.1, 0.75, 0.04, 0.02)
    assert _turn(area, 3) == FocusArea(0.75, 0.9, 0.02, 0.04)


def test_smooth_curve_hits_its_points_without_overshoot():
    points = [(0, 0), (42 / 255, 28 / 255), (128 / 255, 128 / 255), (213 / 255, 230 / 255), (1, 1)]
    curve = smooth_curve(points)
    for x, y in points:
        assert np.interp(x * _CURVE_STEPS, np.arange(_CURVE_STEPS + 1), curve) == pytest.approx(y, abs=1e-3)
    assert (np.diff(curve) >= 0).all()


def test_velvia_adds_contrast_and_colour():
    assert {"Fuji Velvia 50", "Fuji Velvia 100"} <= set(available_looks())
    look = Look("Fuji Velvia 50")
    dark, light = look.apply(flat(0.05)).mean(), look.apply(flat(0.6)).mean()
    assert dark < 0.05 and light > 0.6
    green = flat(0) + np.array([0.1, 0.2, 0.08], np.float32)
    before, after = green[0, 0], look.apply(green)[0, 0]
    assert after.max() / after.min() > before.max() / before.min()
    assert np.allclose(look.apply(flat(0)), 0) and np.allclose(look.apply(flat(1)), 1, atol=1e-3)


def test_overall_curve_keeps_hue():
    orange = (flat(0) + np.array([0.8, 0.4, 0.1], np.float32))
    curved = load_look("Fuji Velvia 50")._overall_curve(orange)
    hue = lambda image: cv2.cvtColor(image, cv2.COLOR_RGB2HSV)[0, 0, 0]
    assert hue(curved.astype(np.float32)) == pytest.approx(hue(orange), abs=0.1)


def test_look_strength():
    image = flat(0.1)
    full, half = Look("Fuji Velvia 50").apply(image), Look("Fuji Velvia 50", 50).apply(image)
    assert np.allclose(half, (full + image) / 2, atol=1e-6)
    assert Look("Fuji Velvia 50", 0).apply(image) is image
    with pytest.raises(ValueError):
        Look("../evil")
