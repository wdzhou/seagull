"""Where the camera focused, read from the raw file's maker notes.

Tag layouts follow ExifTool's documentation. Only the D500 and A7 II are covered.
"""

import struct
from dataclasses import dataclass

_HEADER_BYTES = 2 << 20
_TYPE_SIZES = {1: 1, 2: 1, 3: 2, 4: 4, 5: 8, 6: 1, 7: 1, 8: 2, 9: 4, 10: 8}

# D500 autofocus point centres, in sensor pixels from the centre of the frame. The
# selectable points were measured by the Focus-Points Lightroom plugin project; the
# assist points between them are interpolated.
_COLUMNS = (-2360, -2145, -1930, -1405, -1185, -965, -440, -220, 0,
            220, 440, 965, 1185, 1405, 1930, 2145, 2360)
_OUTER_ROW, _INNER_ROW = 195.0, 212.5
_POINT_SIZE = 170
# Points are numbered down columns in this order, each column in this row order.
_COLUMN_ORDER = (9, 10, 11, 8, 7, 12, 13, 14, 15, 16, 17, 6, 5, 4, 3, 2, 1)
_ROW_ORDER = "EDCBAFGHI"


@dataclass(frozen=True)
class FocusArea:
    """A focus box, as fractions of the photo's width and height."""

    x: float  # centre
    y: float
    width: float
    height: float


def read_focus(path, width, height, flip) -> tuple[FocusArea, ...]:
    """Focus areas on the decoded photo; empty if focus was manual or not recorded.

    `width` and `height` are the decoded size and `flip` is LibRaw's orientation code
    already applied to it (3 = 180°, 5 = 90° left, 6 = 90° right).
    """
    try:
        with open(path, "rb") as fh:
            data = fh.read(_HEADER_BYTES)
        if flip in (5, 6):
            width, height = height, width  # the camera records unrotated positions
        areas = _read_areas(data, width, height)
    except (OSError, struct.error, KeyError, IndexError, ZeroDivisionError):
        return ()
    return tuple(
        _turn(a, flip) for a in areas if 0 <= a.x <= 1 and 0 <= a.y <= 1
    )


def _turn(area, flip):
    x, y, w, h = area.x, area.y, area.width, area.height
    return {
        3: FocusArea(1 - x, 1 - y, w, h),
        5: FocusArea(y, 1 - x, h, w),
        6: FocusArea(1 - y, x, h, w),
    }.get(flip, area)


def _order(data, offset):
    return {b"II": "<", b"MM": ">"}[data[offset:offset + 2]]


def _directory(data, base, offset, order):
    """Tags of one TIFF directory, as {tag: (value bytes, position in file)}."""
    start = base + offset
    count, = struct.unpack_from(order + "H", data, start)
    tags = {}
    for entry in range(start + 2, start + 2 + 12 * count, 12):
        tag, kind, items = struct.unpack_from(order + "HHI", data, entry)
        size = _TYPE_SIZES.get(kind, 1) * items
        position = entry + 8
        if size > 4:
            position = base + struct.unpack_from(order + "I", data, position)[0]
        tags[tag] = data[position:position + size], position
    return tags


def _pointer(tags, tag, order):
    return struct.unpack(order + "I", tags[tag][0])[0]


def _read_areas(data, width, height):
    order = _order(data, 0)
    main = _directory(data, 0, struct.unpack_from(order + "I", data, 4)[0], order)
    exif = _directory(data, 0, _pointer(main, 0x8769, order), order)
    model = main[0x0110][0].rstrip(b"\0 ")
    note = exif[0x927C][1]
    if model == b"NIKON D500":
        base = note + 10  # after "Nikon\0" and a version
        order = _order(data, base)
        tags = _directory(data, base, struct.unpack_from(order + "I", data, base + 4)[0], order)
        return _nikon(tags[0x00B7][0], order, width, height)
    if model == b"ILCE-7M2":
        return _sony(_directory(data, 0, note, order), order)
    return ()


def _nikon(info, order, width, height):
    if info[:4] != b"0101":
        return ()
    if info[4] == 1:  # live view: a box in its own coordinate system
        full_w, full_h, x, y, w, h = struct.unpack_from(order + "6H", info, 0x46)
        return (FocusArea(x / full_w, y / full_h, w / full_w, h / full_h),) if x and y else ()
    if info[6] != 7:  # manual focus, or no focus reached
        return ()
    in_focus = info[0x30:0x30 + 20]
    points = [i + 1 for i in range(153) if in_focus[i // 8] >> (i % 8) & 1]
    if not points and 1 <= info[0x44] <= 153:
        points = [info[0x44]]
    return tuple(_nikon_point(p, width, height) for p in points)


def _nikon_point(number, width, height):
    column = _COLUMN_ORDER[(number - 1) // 9]
    row = ord(_ROW_ORDER[(number - 1) % 9]) - ord("E")
    pitch = _INNER_ROW if 4 <= column <= 14 else _OUTER_ROW
    return FocusArea(
        0.5 + _COLUMNS[column - 1] / width, 0.5 + row * pitch / height,
        _POINT_SIZE / width, _POINT_SIZE / height,
    )


def _sony(tags, order):
    if tags[0x201B][0][0] == 0:  # manual focus
        return ()
    area = tags[0x201C][0][0]
    if area == 1:
        x, y = 0.5, 0.5
    elif area == 3:  # flexible spot, on a 640 x 480 grid
        x, y = struct.unpack(order + "2H", tags[0x201D][0])
        if not (x or y):
            return ()
        x, y = x / 640, y / 480
    else:  # wide and zone modes do not record which spot was used
        return ()
    # The A7 II does not record the box size; this is about its medium spot.
    return (FocusArea(x, y, 0.07, 0.105),)
