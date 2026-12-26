"""An edit: the full set of step settings for one photo, and how to run it."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field, fields, replace

import numpy as np

from .steps import Exposure, Gnd, HighlightsShadows, Look, Rotate, Tone

# Order of processing. Everything before Tone works in scene-linear light.
PIPELINE = (Exposure, Rotate, Gnd, HighlightsShadows, Tone, Look)
BAND_ROWS = 32


@dataclass(frozen=True)
class Edits:
    exposure: Exposure = field(default_factory=Exposure)
    rotate: Rotate = field(default_factory=Rotate)
    gnd: Gnd = field(default_factory=Gnd)
    highlights_shadows: HighlightsShadows = field(default_factory=HighlightsShadows)
    tone: Tone = field(default_factory=Tone)
    look: Look = field(default_factory=Look)

    def change(self, key, **settings) -> "Edits":
        """Return a copy with some settings of one step changed."""
        return replace(self, **{key: replace(getattr(self, key), **settings)})

    def render(self, linear, finish=lambda image: image):
        """Run every step, then `finish`, which must work on each pixel independently.

        Input is scene-linear, and `finish` receives display-linear Rec.2020. The
        per-pixel steps at the end run on bands of rows in parallel: a full-size
        photo then needs a fraction of the memory, and bands fit the processor cache.
        """
        steps = [getattr(self, step.key) for step in PIPELINE]
        split = max((i + 1 for i, step in enumerate(steps) if not step.per_pixel), default=0)
        for step in steps[:split]:
            linear = step.apply(linear)

        def work(top):
            band = linear[top:top + BAND_ROWS]
            for step in steps[split:]:
                band = step.apply(band)
            return finish(band)

        first = work(0)
        out = np.empty((linear.shape[0], *first.shape[1:]), first.dtype)
        out[:BAND_ROWS] = first

        def store(top):
            out[top:top + BAND_ROWS] = work(top)

        with ThreadPoolExecutor(8) as pool:
            list(pool.map(store, range(BAND_ROWS, linear.shape[0], BAND_ROWS)))
        return out

    def to_dict(self) -> dict:
        return {step.key: asdict(getattr(self, step.key)) for step in PIPELINE}

    @classmethod
    def from_dict(cls, data: dict) -> "Edits":
        """Settings that are absent keep their defaults; unknown ones are ignored."""
        steps = {}
        for step in PIPELINE:
            known = {f.name for f in fields(step)}
            saved = data.get(step.key, {})
            steps[step.key] = step(**{k: v for k, v in saved.items() if k in known})
        return cls(**steps)
