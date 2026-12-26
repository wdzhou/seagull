"""Film looks read from Lightroom preset files (.xmp).

Adobe does not publish how its sliders work, so this is an approximation:

- The point curves (overall, then red, green and blue) are applied as written.
- Hue, saturation and luminance per colour, overall saturation, and shadow and
  highlight tinting are applied with our own formulas, scaled to look similar.
- Contrast, highlights, shadows, whites, blacks, clarity, grain, sharpening and the
  Adobe base profile are not applied.
"""

import colorsys
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from xml.etree import ElementTree

import cv2
import numpy as np

LOOKS_FOLDER = Path(__file__).parent.parent / "looks"

_CRS = "{http://ns.adobe.com/camera-raw-settings/1.0/}"
_RDF = "{http://www.w3.org/1999/02/22-rdf-syntax-ns#}"
_BANDS = {"Red": 0, "Orange": 30, "Yellow": 60, "Green": 120, "Aqua": 180,
          "Blue": 240, "Purple": 270, "Magenta": 300}
_HUE_DEGREES = 30.0  # hue slider at 100: roughly one colour name along
_LUMINANCE = 0.5  # luminance slider at 100, on a fully saturated colour
_TINT = 0.25  # colour grading saturation at 100
_CURVE_STEPS = 4096
_LUMA = np.array([[0.2627, 0.6780, 0.0593]], np.float32)  # Rec.2020


def encode(linear):
    """The sRGB transfer curve. Input must be 0..1."""
    curved = np.float32(1.055) * cv2.pow(linear, 1 / 2.4) - np.float32(0.055)
    return np.where(linear <= 0.0031308, linear * np.float32(12.92), curved)


def decode(encoded):
    curved = cv2.pow((encoded + np.float32(0.055)) / np.float32(1.055), 2.4)
    return np.where(encoded <= 0.04045, encoded / np.float32(12.92), curved)


@lru_cache
def available_looks() -> tuple[str, ...]:
    return tuple(sorted(p.stem for p in LOOKS_FOLDER.glob("*.xmp")))


@lru_cache
def load_look(name) -> "PresetLook":
    return parse_preset((LOOKS_FOLDER / f"{name}.xmp").read_bytes())


@dataclass(frozen=True, eq=False)
class PresetLook:
    overall: np.ndarray  # _CURVE_STEPS + 1 entries, encoded in, encoded out
    channels: np.ndarray  # one such curve each for red, green and blue
    hue: np.ndarray  # 361 entries: degrees to add at each hue
    saturation: np.ndarray  # 361 entries: factor
    luminance: np.ndarray  # 361 entries: factor minus one, at full saturation
    shadow_tint: np.ndarray  # RGB offset
    highlight_tint: np.ndarray

    def apply(self, linear, amount):
        """Display-linear in and out."""
        linear = np.clip(linear, 0, 1)
        rgb = encode(linear)
        rgb = self._overall_curve(rgb)
        rgb = np.dstack([self._curve(rgb[..., c], self.channels[c]) for c in range(3)])

        hue, saturation, value = cv2.split(cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV))
        band = np.rint(hue).astype(np.int32)
        value = value * (1 + self.luminance[band] * saturation)
        saturation = np.minimum(saturation * self.saturation[band], 1)
        hue = (hue + self.hue[band]) % 360
        rgb = cv2.cvtColor(cv2.merge([hue, saturation, value]), cv2.COLOR_HSV2RGB)

        light = np.clip(cv2.transform(rgb, _LUMA), 0, 1)[..., None]
        middle = light * (1 - light)  # keeps pure black and white untinted
        rgb = rgb + middle * ((1 - light) * self.shadow_tint + light * self.highlight_tint)

        styled = decode(np.clip(rgb, 0, 1).astype(np.float32))
        return styled if amount == 1 else linear + np.float32(amount) * (styled - linear)

    def _overall_curve(self, rgb):
        """Curve the largest and smallest channel and keep the middle one in proportion.

        This is how Adobe's DNG reference code applies a tone curve. Unlike a plain
        per-channel curve it does not change hue, so orange does not turn red.
        """
        low, high = rgb.min(axis=2, keepdims=True), rgb.max(axis=2, keepdims=True)
        new_low, new_high = self._curve(low, self.overall), self._curve(high, self.overall)
        return new_low + (rgb - low) * (new_high - new_low) / np.maximum(high - low, 1e-6)

    @staticmethod
    def _curve(channel, table):
        position = channel * _CURVE_STEPS
        index = np.minimum(position.astype(np.int32), _CURVE_STEPS - 1)
        low = table[index]
        return low + (position - index.astype(np.float32)) * (table[index + 1] - low)


def parse_preset(xml: bytes) -> PresetLook:
    root = ElementTree.fromstring(xml)
    settings = root.find(f".//{_RDF}Description")
    if settings is None:
        raise ValueError("not a Lightroom preset")

    def number(name, default=0.0):
        return float(settings.get(_CRS + name, default))

    def curve(name):
        points = [
            tuple(float(v) / 255 for v in item.text.split(","))
            for item in settings.findall(f"{_CRS}{name}/{_RDF}Seq/{_RDF}li")
        ]
        return smooth_curve(points or [(0, 0), (1, 1)])

    channels = np.stack([curve(f"ToneCurvePV2012{c}") for c in ("Red", "Green", "Blue")])

    def per_hue(kind):
        values = [number(f"{kind}Adjustment{band}") / 100 for band in _BANDS]
        return np.interp(np.arange(361), [*_BANDS.values(), 360], [*values, values[0]])

    def tint(region):
        rgb = colorsys.hsv_to_rgb(number(f"ColorGrade{region}Hue") / 360, 1, 1)
        colour = np.array(rgb) - float(_LUMA[0] @ np.array(rgb))
        # x 4 because the light * (1 - light) weight peaks at a quarter.
        return (colour * number(f"ColorGrade{region}Sat") / 100 * _TINT * 4).astype(np.float32)

    overall_saturation = 1 + number("Saturation") / 100
    return PresetLook(
        overall=curve("ToneCurvePV2012").astype(np.float32),
        channels=channels.astype(np.float32),
        hue=(per_hue("Hue") * _HUE_DEGREES).astype(np.float32),
        saturation=((1 + per_hue("Saturation")) * overall_saturation).astype(np.float32),
        luminance=(per_hue("Luminance") * _LUMINANCE).astype(np.float32),
        shadow_tint=tint("Shadow"),
        highlight_tint=tint("Highlight"),
    )


def smooth_curve(points) -> np.ndarray:
    """Sample a smooth curve through the points that never overshoots between them."""
    x, y = np.array(sorted(points)).T
    gaps = np.diff(x)
    slopes = np.diff(y) / gaps
    tangents = np.empty_like(x)
    tangents[0], tangents[-1] = slopes[0], slopes[-1]
    same_way = slopes[:-1] * slopes[1:] > 0
    tangents[1:-1] = 0
    left, right = 2 * gaps[1:] + gaps[:-1], gaps[1:] + 2 * gaps[:-1]
    with np.errstate(divide="ignore"):
        mean = (left + right) / (left / slopes[:-1] + right / slopes[1:])
    tangents[1:-1][same_way] = mean[same_way]

    grid = np.linspace(0, 1, _CURVE_STEPS + 1)
    i = np.clip(np.searchsorted(x, grid, "right") - 1, 0, len(gaps) - 1)
    t = np.clip((grid - x[i]) / gaps[i], 0, 1)
    return np.clip(
        y[i] * (1 + 2 * t) * (1 - t) ** 2 + tangents[i] * gaps[i] * t * (1 - t) ** 2
        + y[i + 1] * t * t * (3 - 2 * t) + tangents[i + 1] * gaps[i] * t * t * (t - 1),
        0, 1,
    )
