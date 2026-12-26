"""Edits saved next to the photo, as `DSC_0001.NEF.seagull.json`."""

import json
import os
from pathlib import Path

from .edits import Edits

VERSION = 2  # 2: highlights and shadows are in EV; 1 had them as -100 to 100


class SidecarError(Exception):
    """A sidecar exists but cannot be used. It must not be overwritten."""


def sidecar_path(photo_path) -> Path:
    photo_path = Path(photo_path)
    return photo_path.with_name(photo_path.name + ".seagull.json")


def _percent_to_ev(edits: dict) -> dict:
    """Version 1 settings in EV: 100 stood for 1.5 stops of highlights, 2 of shadows."""
    step = dict(edits.get("highlights_shadows", {}))
    for name, full in (("highlights", 1.5), ("shadows", 2.0)):
        if name in step:
            step[name] = round(step[name] / 100 * full, 2)
    return {**edits, "highlights_shadows": step}


def load_edits(photo_path) -> Edits:
    path = sidecar_path(photo_path)
    try:
        data = json.loads(path.read_text("utf-8"))
        if data["version"] > VERSION:
            raise SidecarError(f"{path.name} was saved by a newer version of Seagull")
        edits = data["edits"]
        if data["version"] < 2:
            edits = _percent_to_ev(edits)
        return Edits.from_dict(edits)
    except FileNotFoundError:
        return Edits()
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        raise SidecarError(f"{path.name} cannot be read: {exc}") from exc


def save_edits(photo_path, edits: Edits) -> None:
    path = sidecar_path(photo_path)
    text = json.dumps({"version": VERSION, "edits": edits.to_dict()}, indent=2) + "\n"
    temp = path.with_name(path.name + ".tmp")
    try:
        temp.write_text(text, "utf-8")
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)
