"""Renders a still of each examples/remix_*.py sketch, plus a contact sheet.

Each remix defines ``Remix`` (a kiln.App) and ``W, H``. A still is the frame after
``--frames`` frames of the sketch running with no input except an optional scripted
mouse path, so the image shows what someone sees a few seconds in.

The stills and the sheet go to build/remix_stills/ (git-ignored) unless ``--out`` says
otherwise.

Run: uv run python scripts/render_remix_stills.py [--frames 240] [--only NAME] [--out DIR]
"""

import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from kiln.testing import MouseMove, render_frames

ROOT = Path(__file__).resolve().parent.parent
EXAMPLES = ROOT / "examples"
DEFAULT_OUT = ROOT / "build" / "remix_stills"


def load(path: Path):
    if str(EXAMPLES) not in sys.path:
        sys.path.insert(0, str(EXAMPLES))
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def mouse_path(w: int, h: int, frames: int) -> list:
    """A slow loop through the middle of the window, so interactive pieces show it."""
    t = np.linspace(0, 2 * np.pi, frames)
    xs = w / 2 + w * 0.22 * np.cos(t)
    ys = h / 2 + h * 0.18 * np.sin(2 * t)
    return [(i, MouseMove(float(x), float(y))) for i, (x, y) in enumerate(zip(xs, ys, strict=True))]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--frames", type=int, default=240)
    parser.add_argument("--only", help="render only remix_<NAME>.py")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    paths = sorted(EXAMPLES.glob("remix_*.py"))
    if args.only:
        paths = [p for p in paths if p.stem == f"remix_{args.only}"]
    stills = []
    for path in paths:
        module = load(path)
        w, h = module.W, module.H
        events = mouse_path(w, h, args.frames) if getattr(module, "MOUSE_IN_STILL", True) else []
        pixels = render_frames(module.Remix(), frames=args.frames, size=(w, h), events=events)
        out = args.out / f"{path.stem}.png"
        Image.fromarray(pixels, "RGBA").convert("RGB").save(out)
        stills.append(out)
        print(f"{out}  ({w}x{h}, frame {args.frames})")

    if len(stills) > 1:
        thumbs = [Image.open(p).resize((480, 300)) for p in stills]
        cols = 3
        rows = -(-len(thumbs) // cols)
        sheet = Image.new("RGB", (cols * 480, rows * 300), (20, 13, 11))
        for i, thumb in enumerate(thumbs):
            sheet.paste(thumb, ((i % cols) * 480, (i // cols) * 300))
        sheet.save(args.out / "contact_sheet.png")
        print(args.out / "contact_sheet.png")


if __name__ == "__main__":
    main()
