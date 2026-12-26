# Credits and third-party material

Seagull is under the MIT license (see `LICENSE`). It includes this work by others:

- **Velvia presets**, `seagull/looks/*.xmp`, from
  [EmulsionPresets](https://github.com/peva3/EmulsionPresets), copyright (c) 2026 peva3, MIT
  license (see `seagull/looks/LICENSE`). Unmodified.
- **Nikon D500 focus point positions**, the coordinate constants in `seagull/core/focus.py`, from
  [Focus-Points](https://github.com/FocusPointsLrC/Focus-Points), original work (c) Whizzbang
  Inc, modifications (c) 2026 Karsten Gieselmann, Apache License 2.0 (see
  `LICENSES/Apache-2.0.txt`). Changed: converted to offsets from the centre of the frame, with
  the points in between interpolated.

These were used as references, with no code copied:

- [ExifTool](https://exiftool.org) by Phil Harvey, for the layout of camera maker notes.
- [darktable](https://www.darktable.org), for how editing features should behave.
- Adobe's DNG reference code, for the idea of a tone curve that keeps hue.

Libraries such as Qt (PySide6, LGPL), LibRaw (through rawpy), OpenCV, NumPy, Pillow and tifffile
are installed separately under their own licenses and are not part of this repository.

Product names belong to their owners. Seagull is not affiliated with or endorsed by Adobe,
Fujifilm, Nikon or Sony.
