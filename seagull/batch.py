"""Commands without the window: export many photos, and stack a burst."""

import argparse
import sys
from pathlib import Path

from .core.output import export
from .core.raw import RawError, bare_name
from .core.sidecar import SidecarError, load_edits
from .core.stack import StackError, create_stack, load_photo


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="seagull-batch", description="Export many photos, using each photo's saved edits.")
    parser.add_argument("photos", nargs="+", type=Path)
    parser.add_argument("-o", "--output", type=Path, required=True, help="folder for the exports")
    parser.add_argument("-f", "--format", choices=("jpg", "tif"), default="jpg")
    parser.add_argument("-q", "--quality", type=int, default=92, help="JPEG quality")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    args.output.mkdir(parents=True, exist_ok=True)

    failures = 0
    for path in args.photos:
        target = args.output / f"{bare_name(path)}.{args.format}"
        try:
            if target.exists() and not args.overwrite:
                raise FileExistsError(f"{target} already exists (use --overwrite)")
            export(load_photo(path), load_edits(path), target, args.quality)
            print(f"{path} -> {target}")
        except (RawError, SidecarError, OSError) as exc:
            failures += 1
            print(f"{path}: {exc}", file=sys.stderr)
    return 1 if failures else 0


def stack_main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="seagull-stack", description="Combine the raw photos of one burst into a cleaner one."
    )
    parser.add_argument("photos", nargs="+", type=Path)
    args = parser.parse_args(argv)
    try:
        result = create_stack(args.photos, lambda text: print(text, file=sys.stderr))
    except (StackError, RawError, OSError) as exc:
        print(exc, file=sys.stderr)
        return 1
    for name in result.left_out:
        print(f"{name} could not be aligned and was left out", file=sys.stderr)
    print(result.path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
