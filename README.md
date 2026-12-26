# Seagull

A desktop raw photo editor for macOS. Reads Nikon D500 (`.NEF`) and Sony A7 II (`.ARW`) files.

## Run

Double-click `Seagull.command`, or:

    .venv/bin/seagull [photo]

First-time setup (Python 3.11 or later):

    python3.13 -m venv .venv
    .venv/bin/pip install -e '.[dev]'

## Use

- Open with ⌘O or drag a photo in. Export with ⌘E to 8-bit JPEG or 16-bit TIFF, both sRGB.
- Exposure: ±5 EV. Straighten: ±15° in 0.05° steps, cropped to hide empty corners.
  Rotate by quarter turns with ⌘[ and ⌘].
- Double-click a slider to zero it.
- The original is never changed. Edits save automatically to `<photo>.seagull.json` beside it.

Export many photos with their saved edits:

    .venv/bin/seagull-batch ~/Pictures/trip/*.NEF -o ~/Desktop/out -f tif

## Design

`seagull/core` is the image engine and never imports Qt; `seagull/ui` is the window. The
window and the batch command run the same pipeline:

    raw decode -> exposure -> rotate -> tone -> sRGB -> file

Pixels are float32 linear Rec.2020 until the tone step. To add a feature, write a step in
`core/steps.py` and add it to `Edits` and `PIPELINE` in `core/edits.py`; saving, export and
batch then pick it up, and the window needs a control for it.

darktable is the reference for how features should behave. Decoding uses LibRaw with all
per-image automatic adjustments off, so one edit gives the same result across a shoot.

## Test

    .venv/bin/pytest

## Planned

Split GND, film looks (Lightroom `.xmp` presets and HaldCLUT, starting with Velvia), and
sharpening matched to a reference image.
