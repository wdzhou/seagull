"""An edit: the full set of step settings for one photo, and how to run it."""

from dataclasses import asdict, dataclass, field, fields, replace

from .steps import Exposure, Rotate, Tone

# Order of processing. Everything before Tone works in scene-linear light.
PIPELINE = (Exposure, Rotate, Tone)


@dataclass(frozen=True)
class Edits:
    exposure: Exposure = field(default_factory=Exposure)
    rotate: Rotate = field(default_factory=Rotate)
    tone: Tone = field(default_factory=Tone)

    def change(self, key, **settings) -> "Edits":
        """Return a copy with some settings of one step changed."""
        return replace(self, **{key: replace(getattr(self, key), **settings)})

    def render(self, linear):
        """Run every step. Input is scene-linear, output is display-linear Rec.2020."""
        for step in PIPELINE:
            linear = getattr(self, step.key).apply(linear)
        return linear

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
