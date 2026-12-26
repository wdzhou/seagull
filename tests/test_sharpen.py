import cv2
import numpy as np
import pytest
from PIL import Image

from seagull.core.edits import Edits
from seagull.core.metadata import Metadata
from seagull.core.output import develop, export
from seagull.core.raw import Photo
from seagull.core.reference import MatchError, load_picture, suggest
from seagull.core.steps import Resize, Sharpen


def scene(seed, height=900, width=1300):
    """Flat shapes of different brightness, like silhouettes against a sky, 0..1."""
    rng = np.random.default_rng(seed)
    big = np.full((height * 4, width * 4), 0.7, np.float32)
    for _ in range(40):
        x, y = rng.integers(0, width * 4), rng.integers(0, height * 4)
        size = rng.integers(150, 500, 2).tolist()
        cv2.ellipse(big, (int(x), int(y)), size, float(rng.uniform(0, 180)), 0, 360,
                    float(rng.uniform(0.15, 0.85)), -1)
    small = cv2.resize(big, (width, height), interpolation=cv2.INTER_AREA)
    return cv2.GaussianBlur(small, (0, 0), 0.6)


def picture(light, noise=0.0):
    light = light + np.random.default_rng(9).normal(0, noise, light.shape).astype(np.float32)
    return np.uint8(np.clip(np.dstack([light] * 3), 0, 1) * 255 + 0.5)


def sharpened(image, amount, radius):
    out = Sharpen(amount, radius, masking=0).apply(image.astype(np.float32) / 255)
    return np.uint8(out * 255 + 0.5)


def test_resize_keeps_proportions_and_never_enlarges():
    assert Resize(1700).output_size(5600, 3728) == (1700, 1132)
    assert Resize(1700).output_size(3728, 5600) == (1132, 1700)
    assert Resize(9000).output_size(5600, 3728) == (5600, 3728) == Resize().output_size(5600, 3728)
    assert Resize(300).apply(np.zeros((400, 600, 3), np.float32)).shape == (200, 300, 3)


def test_sharpening_raises_edges_and_leaves_flat_areas():
    image = np.full((60, 90, 3), 0.3, np.float32)
    image[:, 45:] = 0.6
    out = Sharpen(100, 1.5, 30).apply(image)
    assert out[30, 46, 0] > 0.62 and out[30, 43, 0] < 0.28
    assert np.allclose(out[:, :30], 0.3, atol=1e-5) and np.allclose(out[:, 60:], 0.6, atol=1e-5)
    assert np.ptp(out, axis=2).max() < 1e-6  # grey stays grey
    assert Sharpen(0).apply(image) is image


def test_masking_keeps_noise_down_but_not_edges():
    noisy = picture(scene(1), noise=0.006).astype(np.float32) / 255
    smooth = (slice(0, 1), slice(0, 1))
    full, masked = Sharpen(100, 1.5, 0).apply(noisy), Sharpen(100, 1.5, 50).apply(noisy)
    change = lambda out: np.abs(out - noisy)[..., 0]
    steep = cv2.Laplacian(cv2.GaussianBlur(noisy[..., 0], (0, 0), 1.5), cv2.CV_32F)
    edges, smooth = np.abs(steep) > 0.03, np.abs(steep) < 0.002
    assert change(masked)[smooth].mean() < 0.1 * change(full)[smooth].mean()
    assert change(masked)[edges].mean() > 0.9 * change(full)[edges].mean()


def test_export_is_resized_and_preview_matches_it(tmp_path):
    pixels = np.dstack([scene(2)] * 3) * 0.5
    edits = Edits().change("resize", long_edge=500).change("sharpen", amount=80, radius=1.2)
    photo = Photo(tmp_path / "A.NEF", pixels, Metadata())
    assert Image.open(export(photo, edits, tmp_path / "a.png".replace("png", "jpg"))).size == (500, 346)
    small = cv2.resize(pixels, None, fx=0.6, fy=0.6, interpolation=cv2.INTER_AREA)
    preview = develop(small, edits, np.uint8, scale=0.6)
    full = develop(pixels, edits, np.uint8)
    assert preview.shape == full.shape == (*full.shape[:2], 3)
    assert np.abs(preview.astype(int) - full).mean() < 1


def test_radius_shrinks_with_the_preview():
    image = np.full((60, 90, 3), 0.3, np.float32)
    image[:, 45:] = 0.6
    edits = Edits().change("sharpen", amount=100, radius=4, masking=0)
    assert np.allclose(edits.finish(image, 0.25), Sharpen(100, 1, 0).apply(image))


@pytest.mark.parametrize("amount, radius", [(50, 1.5), (90, 0.8)])
def test_reference_sharpening_is_found_again(amount, radius):
    # The reference is a different picture, so only the character of its edges can match.
    reference = sharpened(picture(scene(3)), amount, radius)
    found = suggest(picture(scene(4)), reference)
    assert not found.already_sharper
    assert found.sharpen.amount == pytest.approx(amount, abs=20)
    assert found.sharpen.radius == pytest.approx(radius, abs=0.5)


def test_softer_reference_asks_for_nothing():
    soft = cv2.GaussianBlur(picture(scene(3)), (0, 0), 1.2)
    found = suggest(picture(scene(4)), soft)
    assert found.already_sharper and found.sharpen.amount == 0


def test_noisy_photo_gets_an_edge_mask():
    found = suggest(picture(scene(4), noise=0.008), sharpened(picture(scene(3)), 60, 1.5))
    assert found.sharpen.masking >= 10


def test_unusable_references_are_explained(tmp_path):
    with pytest.raises(MatchError, match="reference picture has too few"):
        suggest(picture(scene(4)), np.full((300, 400, 3), 90, np.uint8))
    with pytest.raises(MatchError):
        suggest(picture(scene(4)), np.zeros((8, 8, 3), np.uint8))
    (tmp_path / "x.jpg").write_bytes(b"no")
    for name in ("x.jpg", "absent.jpg"):
        with pytest.raises(MatchError):
            load_picture(tmp_path / name)
