"""Cutting the figures off a scanned plate: ``cutout`` returns one transparent Image each.

The steps, all on the CPU (no window is needed):

1. The paper colour is the median of the page's border. A pixel is ink by how far it
   is from the paper, how much darker, and how much more saturated (a blurred copy of
   the page is measured, so scan noise does not speckle).
2. Ink is dilated a little and labelled (Numba), so the strokes and washes of one figure
   join into one region. A region is a figure when its own ink covers ``min_area`` of
   the page: specks, page numbers and captions have less.
3. A figure's alpha is its own ink only (never the dilated region, so a label next to
   a fish is not glued on), closed over small gaps, with enclosed holes filled.
4. The figure is cropped and turned so its long axis (the principal axis of its alpha)
   lies along +X.
"""

from os import PathLike

import numpy as np
from PIL import Image as _PILImage

from kiln.graphics.image import Image, _pixels_from_pil

_BLUR = 3  # the box (pixels) the page is averaged over before measuring ink


def _box_blur(rgb: np.ndarray, size: int) -> np.ndarray:
    """Averages each pixel with its (size x size) neighbourhood, edges repeated."""
    r = size // 2
    padded = np.pad(rgb, ((r, r), (r, r), (0, 0)), mode="edge")
    h, w = rgb.shape[:2]
    total = np.zeros_like(rgb)
    for dy in range(size):
        for dx in range(size):
            total += padded[dy : dy + h, dx : dx + w]
    return total / (size * size)


def _paper(rgb: np.ndarray, border: int) -> np.ndarray:
    """The paper colour: the median of the page's border."""
    samples = np.concatenate(
        [
            rgb[:border].reshape(-1, 3),
            rgb[-border:].reshape(-1, 3),
            rgb[:, :border].reshape(-1, 3),
            rgb[:, -border:].reshape(-1, 3),
        ]
    )
    bright = samples[samples.max(axis=1) > 0.4]  # a dark scan edge is not paper
    return np.median(bright if len(bright) else samples, axis=0)


def _ink(rgb: np.ndarray, paper: np.ndarray) -> np.ndarray:
    """How inky each pixel is, 0 for the paper: its distance from the paper, darkness, chroma."""
    value = rgb.max(axis=-1)
    chroma = value - rgb.min(axis=-1)
    dist = np.linalg.norm(np.maximum(paper - rgb, 0.0), axis=-1)  # lighter than paper is not ink
    dark = np.maximum(paper.max() - value, 0.0)
    saturated = np.maximum(chroma - (paper.max() - paper.min()) - 0.035, 0.0)
    return np.maximum.reduce([dist * 1.25, dark * 0.95, saturated * 2.2])


def _rgb(pixels: np.ndarray) -> np.ndarray:
    """Returns (h, w, c) pixels as (h, w, 3) float32 in [0, 1]."""
    a = pixels.astype(np.float32)
    if pixels.dtype == np.uint8:
        a /= 255.0
    if a.shape[2] >= 3:
        return a[..., :3]
    return np.repeat(a[..., :1], 3, axis=2)


def _reading_order(boxes: list[tuple[int, int, int, int]]) -> list[int]:
    """Sorts (x0, y0, x1, y1) boxes into rows, top to bottom, each row left to right.

    A row starts at the topmost box left over and takes every box whose centre lies
    between that box's top and bottom.
    """
    left = sorted(range(len(boxes)), key=lambda i: boxes[i][1])
    order: list[int] = []
    while left:
        first = boxes[left[0]]
        row = [i for i in left if first[1] <= (boxes[i][1] + boxes[i][3]) / 2 <= first[3]]
        row.sort(key=lambda i: boxes[i][0])
        order += row
        left = [i for i in left if i not in row]
    return order


def _turn_to_x(rgba: np.ndarray, pad: int) -> np.ndarray:
    """Rotates an RGBA crop so its alpha's long axis lies along +X, and crops to the alpha."""
    alpha = rgba[..., 3].astype(np.float64)
    ys, xs = np.nonzero(alpha)
    weights = alpha[ys, xs]
    pts = np.stack([xs, ys], axis=1).astype(np.float64)
    centre = (pts * weights[:, None]).sum(axis=0) / weights.sum()
    d = pts - centre
    cov = (d * weights[:, None]).T @ d / weights.sum()
    values, vectors = np.linalg.eigh(cov)
    vx, vy = vectors[:, 1]
    # The axis has no direction: take the turn of at most a quarter turn, so a figure is
    # never turned upside down. A clockwise angle on screen is a negative Pillow angle.
    angle = float(np.degrees(np.arctan2(vy, vx)))
    if angle > 90:
        angle -= 180
    elif angle <= -90:
        angle += 180
    premultiplied = rgba.astype(np.float32)
    premultiplied[..., :3] *= premultiplied[..., 3:] / 255.0
    channels = [
        np.asarray(
            _PILImage.fromarray(premultiplied[..., c], mode="F").rotate(
                angle, resample=_PILImage.Resampling.BICUBIC, expand=True, center=tuple(centre)
            )
        )
        for c in range(4)
    ]
    turned = np.stack(channels, axis=2)
    a = np.clip(turned[..., 3], 0, 255)
    straight = turned[..., :3] * 255.0 / np.maximum(a, 1)[..., None]
    turned[..., :3] = np.where(a[..., None] > 0.5, straight, 0)
    turned[..., 3] = a
    turned = np.clip(turned, 0, 255).astype(np.uint8)
    ys, xs = np.nonzero(turned[..., 3] > 4)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    out = np.zeros((y1 - y0 + 2 * pad, x1 - x0 + 2 * pad, 4), np.uint8)
    out[pad : pad + y1 - y0, pad : pad + x1 - x0] = turned[y0:y1, x0:x1]
    return out


def cutout(
    source: "str | PathLike | Image",
    *,
    threshold: float = 0.1,
    min_area: float = 0.004,
    border: float = 0.02,
    pad: int = 2,
) -> list[Image]:
    """Cuts the figures off a scanned plate, one transparent ``Image`` each.

    The paper is found from the page's border and becomes transparent; what is left
    is split into figures, each cropped, with its alpha from the ink, and turned
    so its long axis lies along +X (a fish swims toward +X, as ``kiln.images`` and
    the agents' headings expect). The ink of a figure's pale washes is kept by
    filling every hole the ink encloses, so a drawn outline is a solid body; a gap that
    is open to the page stays transparent.

    The turn can't tell the head from the tail: a figure's head is at either end of
    its long axis. A figure is never turned by more than a quarter turn, so it is not
    upside down. Figures
    come in reading order: rows from the top, each row left to right, where a row is
    the figures whose centres lie between the top and bottom of its first figure.

    It runs on the CPU, needs no window and is fast enough for a scan of a few
    thousand pixels (about a second; the first call compiles for a second or two more).

    Args:
        source: An image file, or a loaded ``kiln.Image`` of the whole plate.
        threshold: How far from the paper a pixel must be to be ink, 0 to 1 (a
            fraction of the full range). Raise it for a mottled scan, lower it for
            pale washes.
        min_area: How much of the page a figure's ink must cover, as a share, to be
            kept; the rest (specks, page numbers, captions) is dropped.
        border: The share of the page along each edge that is paper by definition: its
            median sets the paper colour, and its ink (a scan edge, a fold) is ignored.
        pad: Transparent pixels left around each figure.

    Returns:
        One ``Image`` (RGBA, 8 bits) per figure, in reading order; an empty list if
        the page is blank.

    Raises:
        ValueError: If ``source`` is an Image that is not loaded, or the arguments
            are out of range.
        OSError: If ``source`` is a file that can't be read.
    """
    if not 0 < threshold < 1 or not 0 < min_area < 1 or not 0 <= border < 0.5 or pad < 0:
        raise ValueError(
            "cutout() needs 0 < threshold < 1, 0 < min_area < 1, 0 <= border < 0.5 and "
            f"pad >= 0, got threshold={threshold}, min_area={min_area}, border={border}, pad={pad}"
        )
    if isinstance(source, Image):
        if source._pixels is None:
            raise ValueError("cutout(): the image is not loaded; call load() first")
        pixels = source._pixels
    else:
        with _PILImage.open(source) as picture:
            pixels = _pixels_from_pil(picture)
    from kiln.graphics import _cutout_kernels as k  # numba loads only when a cut-out is made

    rgb = _rgb(pixels)
    h, w = rgb.shape[:2]
    edge = max(4, round(border * min(h, w)))
    paper = _paper(rgb, edge)
    painted = _ink(_box_blur(rgb, _BLUR), paper) > threshold  # the blur finds the figures
    painted[:edge] = painted[-edge:] = False
    painted[:, :edge] = painted[:, -edge:] = False

    reach = max(2, round(0.0015 * min(h, w)))  # strokes this close are one figure
    labels, count = k.label(k.grow(painted, reach), True)
    if count == 0:
        return []
    ink_count = np.bincount(labels[painted], minlength=count + 1)
    # The edges are measured on the unblurred page, within a pixel of where the blur found ink.
    ink = _ink(rgb, paper)
    painted = k.grow(painted, 1) & (ink > threshold)
    soft = np.clip(ink / (2 * threshold), 0.0, 1.0)

    figures = []
    boxes = []
    close = 2 * reach
    for index in range(1, count + 1):
        if ink_count[index] < min_area * h * w:
            continue
        ys, xs = np.nonzero(labels == index)
        y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
        # A crop with room for the closing, holding only this figure's own ink.
        m = close + 1
        own = np.zeros((y1 - y0 + 2 * m, x1 - x0 + 2 * m), bool)
        own[m:-m, m:-m] = painted[y0:y1, x0:x1] & (labels[y0:y1, x0:x1] == index)
        closed = ~k.grow(~k.grow(own, close), close)  # close small gaps in the outline
        body = k.fill_holes(closed | own)
        parts, n = k.label(body, True)
        areas = np.bincount(parts.ravel(), minlength=n + 1)[1:]  # scan noise leaves specks
        body = np.isin(parts, 1 + np.flatnonzero(areas >= 0.05 * areas.max()))[m:-m, m:-m]
        alpha = np.maximum(soft[y0:y1, x0:x1] * own[m:-m, m:-m], body * 1.0) * body
        rgba = np.empty((y1 - y0, x1 - x0, 4), np.uint8)
        rgba[..., :3] = np.rint(rgb[y0:y1, x0:x1] * 255)
        rgba[..., 3] = np.rint(alpha * 255)
        figures.append(_turn_to_x(rgba, pad))
        boxes.append((x0, y0, x1, y1))
    return [Image.from_pixels(figures[i]) for i in _reading_order(boxes)]
