"""Export many photos without the window, using each photo's saved edits."""

import argparse
import sys
from pathlib import Path

from .core.output import export
from .core.raw import RawError, load_raw
from .core.sidecar import SidecarError, load_edits


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="seagull-batch", description=__doc__)
    parser.add_argument("photos", nargs="+", type=Path)
    parser.add_argument("-o", "--output", type=Path, required=True, help="folder for the exports")
    parser.add_argument("-f", "--format", choices=("jpg", "tif"), default="jpg")
    parser.add_argument("-q", "--quality", type=int, default=92, help="JPEG quality")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    args.output.mkdir(parents=True, exist_ok=True)

    failures = 0
    for path in args.photos:
        target = args.output / f"{path.stem}.{args.format}"
        try:
            if target.exists() and not args.overwrite:
                raise FileExistsError(f"{target} already exists (use --overwrite)")
            export(load_raw(path), load_edits(path), target, args.quality)
            print(f"{path} -> {target}")
        except (RawError, SidecarError, OSError) as exc:
            failures += 1
            print(f"{path}: {exc}", file=sys.stderr)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
