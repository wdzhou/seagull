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
- Double-click a slider to reset it.
- Zoom with ⌘+ and ⌘−, pinch, or a mouse wheel. ⌘0 fits the window and ⌘1 shows 100%.
  Double-click the photo to switch between the two; drag to move around.
- "Show focus point" (F) marks where the camera focused. With it on, 100% goes straight there.
  Manual focus, and the A7 II's wide and zone modes, record no point.
- Highlights and Shadows brighten or darken only the bright or dark regions and keep local
  contrast. Both are in EV: Highlights from -3 to +0.5, Shadows from -1 to +2.
  Areas the sensor recorded as pure white hold no detail and only turn grey.
- Split GND darkens one side of a line by up to 5 stops. Drag the line on the photo to move
  it and the orange handle to turn it; the dashed lines show the transition.
- "Show highlights and shadows" (J) tints bright areas red and dark areas blue in the
  edited photo. Solid colour means clipped. It never appears in exports.
- Look applies a film look such as Fuji Velvia 50, with adjustable strength.
- The original is never changed. Edits save automatically to `<photo>.seagull.json` beside it.

Export many photos with their saved edits:

    .venv/bin/seagull-batch ~/Pictures/trip/*.NEF -o ~/Desktop/out -f tif

## Design

`seagull/core` is the image engine and never imports Qt; `seagull/ui` is the window. The
window and the batch command run the same pipeline:

    raw decode -> exposure -> rotate -> GND -> highlights/shadows -> tone -> look -> sRGB -> file

Pixels are float32 linear Rec.2020 until the tone step. To add a feature, write a step in
`core/steps.py` and add it to `Edits` and `PIPELINE` in `core/edits.py`; saving, export and
batch then pick it up, and the window needs a control for it.

darktable is the reference for how features should behave. Decoding uses LibRaw with all
per-image automatic adjustments off, so one edit gives the same result across a shoot.

Looks are Lightroom `.xmp` presets in `seagull/looks`; drop another one in to add it to the
menu. Only the curves and colour settings are used, and the colour settings are approximated:
see `core/looks.py`. Focus positions come from the maker notes: see `core/focus.py`.

## Test

    .venv/bin/pytest

## License

MIT, see `LICENSE`. Work by others that is included here is listed in `THIRD_PARTY.md`.

## Planned

Sharpening matched to a reference image, and dodge and burn brushes.
