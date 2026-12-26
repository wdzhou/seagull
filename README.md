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
- Export size sets the length of the longer side; 0 is full size. The photo is then shown as
  it will be exported, and 100% is one exported pixel.
- Sharpening works on the finished photo at its export size. "Edges only" keeps it away from
  smooth areas such as sky, where it would bring out noise.
- "Match a reference picture" measures how crisp the edges in any picture are and sets the
  sharpening, and if needed the export size, to look alike. It runs on this Mac only.
- File > Stack Burst (⌘B) combines the raw photos of one burst into a cleaner photo, saved
  beside them as `<first>-<last>.seagull.tif` and opened like any other. Noise falls with the
  square root of the number of frames. Moving things come from one frame only, so they show no
  ghosts but stay noisier. All frames need the same shutter speed, aperture and ISO; a burst
  shot at negative exposure compensation opens at normal brightness.
- The original is never changed. Edits save automatically to `<photo>.seagull.json` beside it.

Export many photos with their saved edits:

    .venv/bin/seagull-batch ~/Pictures/trip/*.NEF -o ~/Desktop/out -f tif

Stack a burst:

    .venv/bin/seagull-stack DSC_4802.NEF DSC_4803.NEF DSC_4804.NEF

## Design

`seagull/core` is the image engine and never imports Qt; `seagull/ui` is the window. The
window and the batch command run the same pipeline:

    raw decode -> exposure -> rotate -> GND -> highlights/shadows -> tone -> look -> sRGB
    -> export size -> sharpening -> file

Pixels are float32 linear Rec.2020 until the tone step. To add a feature, write a step in
`core/steps.py` and add it to `Edits` and `PIPELINE` in `core/edits.py`; saving, export and
batch then pick it up, and the window needs a control for it.

darktable is the reference for how features should behave. Decoding uses LibRaw with all
per-image automatic adjustments off, so one edit gives the same result across a shoot.

Bursts are combined in `core/stack.py`, before any edit. References are measured in
`core/reference.py`. Both files start with a description of the method.

Looks are Lightroom `.xmp` presets in `seagull/looks`; drop another one in to add it to the
menu. Only the curves and colour settings are used, and the colour settings are approximated:
see `core/looks.py`. Focus positions come from the maker notes: see `core/focus.py`.

## Test

    .venv/bin/pytest

## License

MIT, see `LICENSE`. Work by others that is included here is listed in `THIRD_PARTY.md`.

## Planned

Dodge and burn brushes.
