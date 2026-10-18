"""Rebuilds docs/assets/images/kiln-shelf.jpg, the picture of ten museum objects.

A dev-only script: it is not needed to use Kiln, only to rebuild or change the shelf that
examples/33_sprites.py and the "Fired bodies" tutorial cut their figures from.

    uv run python scripts/make_shelf.py [OUT.jpg]   # default: docs/assets/images/kiln-shelf.jpg

For each object in MANIFEST it
  1. downloads the museum's own photograph (the museum's open-access API gives the file),
     scaled down to 1200 pixels on its longer side;
  2. evens out the backdrop, if the object needs it (``flatten`` below);
  3. cuts the object out with ``kiln.cutout``, with the options listed for it, keeping the
     largest figure, and trims the soft shadow under it where listed;
  4. sets it on one even light-grey ground, in a grid of cells with clear gaps.
A single ``kiln.cutout(shelf, holes=0.02)`` then returns the ten objects, in manifest order.

Why the backdrop needs evening out. Museum photographs of objects are shot on a sweep (a paper
or cloth curve) lit from the front, so the ground darkens toward the corners and under the
object. ``cutout`` takes the ground colour from the median of the picture's border and reads
whatever differs from it as ink, so a graded backdrop makes every dark corner part of the
figure. ``flatten`` models the backdrop as a smooth surface (a degree-3 polynomial per channel,
refitted to the pixels that sit close to it, then followed more closely by a normalised
blur), divides the photograph by it and sets the ground to an even grey. The object keeps its
colour relative to the ground. A soft shadow stays, being darker than the ground, so the
objects that cast one are trimmed after the cut.

The photographs are CC0 (see NOTICE); the needed files are fetched at run time, nothing is
stored. It needs the network, numpy, Pillow and kiln, and nothing else.
"""

import io
import json
import sys
import time
import urllib.request
import warnings
from pathlib import Path

import numpy as np
from PIL import Image

import kiln

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT = ROOT / "docs/assets/images/kiln-shelf.jpg"

# The ten objects, in the order they are set on the shelf (left to right, top to bottom) and so
# in the order ``cutout`` returns them. museum: "met", "aic" or "cma"; id: the museum's object id
# (the Met's and the Art Institute's number, the Cleveland Museum's accession number). flat: the
# backdrop is graded, flatten it. options: what ``cutout`` is given for this photograph.
# shadow: trim the soft shadow under the object after the cut. The credits are in NOTICE.
MANIFEST = [
    dict(name="bolti fish dish", museum="met", id="547764", flat=False, options={}, shadow=False),
    dict(
        name="Tell el-Yahudiya fish vessel",
        museum="met",
        id="548322",
        flat=True,
        options={},
        shadow=False,
    ),
    dict(
        name="Tang sancai fish lamp",
        museum="aic",
        id="22207",
        flat=False,
        options={"threshold": 0.22},
        shadow=True,
    ),
    dict(
        name="Niderviller faience trout box",
        museum="cma",
        id="1983.1008",
        flat=True,
        options={"threshold": 0.22},
        shadow=False,
    ),
    dict(
        name="faience fish amulet", museum="met", id="547892", flat=False, options={}, shadow=False
    ),
    dict(
        name="Roman glass fish bottle",
        museum="met",
        id="249494",
        flat=False,
        options={},
        shadow=False,
    ),
    dict(
        name="Roman glass fish flask",
        museum="met",
        id="248939",
        flat=True,
        options={"threshold": 0.22},
        shadow=False,
    ),
    dict(
        name="Nasca twin-fish bridge vessel",
        museum="aic",
        id="6986",
        flat=True,
        options={"threshold": 0.22},
        shadow=True,
    ),
    dict(
        name="Parita turtle jar",
        museum="cma",
        id="1998.30",
        flat=True,
        options={"threshold": 0.22},
        shadow=True,
    ),
    dict(
        name="Colima turtle vessel",
        museum="met",
        id="319065",
        flat=True,
        options={"threshold": 0.22},
        shadow=True,
    ),
]
GROUND = (237, 237, 237)  # the shelf's even ground
CELL = (430, 400)  # one object's cell on the shelf
MARGIN = 50  # clear space inside a cell, so objects are never closer than 100 pixels
COLUMNS = 4
MAX_SIDE = 1200  # each photograph is scaled down to this on its longer side
USER_AGENT = {"User-Agent": "kiln-make-shelf/1.0 (open-access image fetch)"}


def get(url: str, tries: int = 4) -> bytes:
    """Fetches a URL, retrying a few times (the museums' servers are sometimes slow)."""
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(
                urllib.request.Request(url, headers=USER_AGENT), timeout=90
            ) as r:
                return r.read()
        except OSError as error:
            if attempt == tries - 1:
                raise
            print("  retry:", error)
            time.sleep(6 * (attempt + 1))
    raise AssertionError("unreachable")


def image_url(museum: str, ident: str) -> str:
    """The URL of the museum's photograph of an object, from the museum's open-access API."""
    if museum == "met":
        data = json.loads(
            get(f"https://collectionapi.metmuseum.org/public/collection/v1/objects/{ident}")
        )
        if not data.get("isPublicDomain"):
            raise ValueError(f"Met object {ident} is not public domain")
        return data["primaryImage"]
    if museum == "aic":
        api = f"https://api.artic.edu/api/v1/artworks/{ident}?fields=image_id,is_public_domain"
        data = json.loads(get(api))["data"]
        if not data["is_public_domain"]:
            raise ValueError(f"Art Institute object {ident} is not public domain")
        return f"https://www.artic.edu/iiif/2/{data['image_id']}/full/{MAX_SIDE},/0/default.jpg"
    if museum == "cma":
        data = json.loads(get(f"https://openaccess-api.clevelandart.org/api/artworks/{ident}"))[
            "data"
        ]
        if data.get("share_license_status") != "CC0":
            raise ValueError(f"Cleveland object {ident} is not CC0")
        return data["images"]["web"]["url"]
    raise ValueError(f"unknown museum {museum!r}")


def fetch(museum: str, ident: str) -> Image.Image:
    """Downloads an object's photograph as an RGB image of at most MAX_SIDE pixels a side."""
    picture = Image.open(io.BytesIO(get(image_url(museum, ident))))
    picture = picture.convert("RGB")
    picture.thumbnail((MAX_SIDE, MAX_SIDE), Image.Resampling.LANCZOS)
    return picture


def _blur(x: np.ndarray, radius: int) -> np.ndarray:
    """A box blur, three times over (close to a Gaussian), edges repeated."""
    for _ in range(3):
        for axis in (0, 1):
            pad = [(0, 0)] * x.ndim
            pad[axis] = (radius + 1, radius)
            total = np.cumsum(np.pad(x, pad, mode="edge"), axis=axis)
            n = x.shape[axis]
            high = np.take(total, range(2 * radius + 1, 2 * radius + 1 + n), axis=axis)
            low = np.take(total, range(0, n), axis=axis)
            x = (high - low) / (2 * radius + 1)
    return x


def flatten(
    picture: Image.Image, paper: float = 0.93, band: float = 0.06, tol: float = 0.06
) -> Image.Image:
    """Evens out a graded backdrop: divides the picture by a smooth model of it.

    The model is a degree-3 polynomial per channel, fitted to the border band of the picture
    and then refitted six times to every pixel that lies within ``tol`` of the fit (the object,
    its shadow and its highlights fall out). A normalised blur of those ground pixels then
    follows what a polynomial cannot (a spotlight, a vignette). The result puts the ground at
    ``paper`` (0 to 1), a light grey.
    """
    im = np.asarray(picture, np.float32) / 255.0
    h, w = im.shape[:2]
    step = max(1, min(h, w) // 150)  # the fit runs on a coarse grid
    ys, xs = np.mgrid[0:h:step, 0:w:step]
    small = im[::step, ::step]
    u, v = (xs / (w - 1)) * 2 - 1, (ys / (h - 1)) * 2 - 1
    degree = 3
    terms = [u**i * v**j for i in range(degree + 1) for j in range(degree + 1 - i)]
    design = np.stack([t.ravel() for t in terms], axis=1)
    edge = round(band * min(small.shape[:2]))
    ground = np.zeros(small.shape[:2], bool)
    ground[:edge] = ground[-edge:] = True
    ground[:, :edge] = ground[:, -edge:] = True
    for _ in range(6):
        rows = ground.ravel()
        coef = np.linalg.lstsq(design[rows], small.reshape(-1, 3)[rows], rcond=None)[0]
        fit = (design @ coef).reshape(small.shape)
        ground = np.abs(small - fit).max(axis=2) < tol
    radius = max(2, round(0.08 * min(small.shape[:2])))
    model = fit
    for _ in range(4):
        m = ground.astype(np.float32)[..., None]
        near = _blur(small * m, radius) / np.maximum(_blur(m, radius), 1e-6)
        model = np.where(_blur(m, radius) > 0.05, near, fit)  # far from any ground: the polynomial
        ground = np.abs(small - model).max(axis=2) < tol
    full = np.stack(
        [
            np.asarray(
                Image.fromarray(model[..., c].astype(np.float32), mode="F").resize(
                    (w, h), Image.Resampling.BILINEAR
                )
            )
            for c in range(3)
        ],
        axis=-1,
    )
    out = np.clip(im / np.clip(full, 0.05, None) * paper, 0, 1)
    return Image.fromarray((out * 255 + 0.5).astype(np.uint8))


def cut_out(entry: dict) -> Image.Image:
    """Downloads, flattens and cuts one object; returns its largest figure as RGBA."""
    print(f"{entry['name']} ({entry['museum']} {entry['id']})")
    picture = fetch(entry["museum"], entry["id"])
    if entry["flat"]:
        picture = flatten(picture)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # a big object fills the frame: expected
        figures = kiln.cutout(kiln.Image.from_pixels(np.asarray(picture)), **entry["options"])
    figure = max(figures, key=lambda f: f.width * f.height)
    print(f"  {len(figures)} figure(s); kept {figure.width} x {figure.height}")
    pixels = np.array(figure.pixels)
    if entry["shadow"]:
        # A soft contact shadow is neutral grey, darker than the ground and lighter than the
        # object. Only the part below 62% of the object's height is trimmed, so its own
        # highlights stay.
        rgb = pixels[..., :3].astype(int)
        chroma = rgb.max(axis=2) - rgb.min(axis=2)
        value = rgb.max(axis=2)
        shadow = (chroma < 22) & (value > 105) & (value < 228)
        shadow[: int(0.62 * pixels.shape[0])] = False
        pixels[shadow, 3] = 0
    return Image.fromarray(pixels, "RGBA")


def build(out: Path) -> None:
    rows = -(-len(MANIFEST) // COLUMNS)
    shelf = Image.new("RGB", (COLUMNS * CELL[0], rows * CELL[1]), GROUND)
    for i, entry in enumerate(MANIFEST):
        figure = cut_out(entry)
        room = (CELL[0] - 2 * MARGIN, CELL[1] - 2 * MARGIN)
        scale = min(room[0] / figure.width, room[1] / figure.height)
        figure = figure.resize(
            (round(figure.width * scale), round(figure.height * scale)), Image.Resampling.LANCZOS
        )
        col, row = i % COLUMNS, i // COLUMNS
        x = col * CELL[0] + (CELL[0] - figure.width) // 2
        y = row * CELL[1] + (CELL[1] - figure.height) // 2
        shelf.paste(figure, (x, y), figure)
    shelf.save(out, quality=82, optimize=True)
    print("wrote", out)


if __name__ == "__main__":
    build(Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_OUT)
