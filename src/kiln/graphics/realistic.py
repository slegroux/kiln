"""Realistic light for 3D shapes: the room that ``kiln.environment`` names, ready to light with.

A room is a picture of everything around the scene, in every direction: one turn of the
compass across, straight up at the top row and straight down at the bottom one. Its values are
light, not screen colours: a lamp may be 50 times as bright as white paper.

The shader (``shaders/realistic.frag``) reads two images of it: the room itself, which a
polished surface mirrors, and an atlas of seven blurred copies stacked top to bottom. Six are
what a surface of each ``ROUGHNESSES`` mirrors, and the last is the light a matt surface
gathers from its whole half of the room.
"""

from functools import cache
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np

from kiln.graphics.pipeline_cache import next_owner_key

# The roughnesses the room is blurred for; realistic.frag blends between them.
ROUGHNESSES = (0.12, 0.25, 0.4, 0.6, 0.8, 1.0)
_BLUR_W, _BLUR_H = 128, 64
_ROOM_W = 1024  # a picture wider than this is averaged down to it


class Maps(NamedTuple):
    """The pictures a model's material varies by, beside its colour's.

    Attributes:
        rough: A Texture whose green multiplies ``rough`` and whose blue multiplies ``metal``,
            or None.
        bump: A Texture of the surface's small bumps, as normals, or None.
        strength: How much the bumps stand out, 1 as they were made.
    """

    rough: Any
    bump: Any
    strength: float


class Surface(NamedTuple):
    """How a 3D shape reflects light under an environment (``kiln.material`` makes one).

    Attributes:
        metal: 0 for anything that is not metal, 1 for metal.
        rough: 0 for a mirror's polish, 1 for chalk.
        maps: The pictures a ``kiln.Model``'s material varies by, or None.
    """

    metal: float
    rough: float
    maps: Maps | None = None


DEFAULT_SURFACE = Surface(0.0, 0.5)


def _directions(w: int, h: int) -> tuple[np.ndarray, np.ndarray]:
    """The unit vector through each pixel of a ``w`` x ``h`` room, and each row's sine."""
    turn = 2 * np.pi * ((np.arange(w) + 0.5) / w - 0.5)
    down = np.pi * (np.arange(h) + 0.5) / h
    sine = np.sin(down)[:, None]
    y = np.broadcast_to(np.cos(down)[:, None], (h, w))
    return np.stack([sine * np.cos(turn), y, sine * np.sin(turn)], -1), sine[:, 0]


def _soft_box(d, centre, across: float, up: float, colour, edge: float = 0.06) -> np.ndarray:
    """A rectangular lamp seen from the middle of the room, ``across`` and ``up`` its half sizes."""
    c = np.array(centre, float) / np.linalg.norm(centre)
    side = np.cross([0, 1, 0] if abs(c[1]) < 0.95 else [1, 0, 0], c)
    side /= np.linalg.norm(side)
    away = d @ c
    x = d @ side / np.maximum(away, 1e-3)
    y = d @ np.cross(c, side) / np.maximum(away, 1e-3)
    inside = np.clip((across - abs(x)) / edge + 0.5, 0, 1) * np.clip(
        (up - abs(y)) / edge + 0.5, 0, 1
    )
    return (inside * (away > 0))[..., None] * np.array(colour)


def _studio() -> np.ndarray:
    """A dim photographer's studio: a big lamp overhead, a warm strip left, a cool one right."""
    d, _ = _directions(512, 256)
    y = d[..., 1:2]
    walls = np.array([0.055, 0.060, 0.075]) * (0.45 + 0.55 * np.clip(y + 0.3, 0, 1))
    floor = np.array([0.050, 0.035, 0.025]) * np.clip(-y, 0, 1)
    return (
        walls
        + floor
        + _soft_box(d, (-0.25, 1, 0.1), 0.85, 0.42, (3.6, 3.4, 3.1))
        + _soft_box(d, (-1, 0.42, 0.45), 0.22, 0.85, (6.5, 5.2, 3.7))
        + _soft_box(d, (1, 0.35, -0.55), 0.16, 0.95, (2.6, 4.0, 6.6))
        + _soft_box(d, (0.35, 0.3, 1), 0.55, 0.2, (0.8, 0.75, 0.7), 0.3)  # behind the camera
    )


def _unpack_row(data: bytes, at: int, width: int) -> tuple[np.ndarray, int]:
    """One run-length packed row of a .hdr file: ``(4, width)`` bytes, and where the next starts."""
    row = np.empty((4, width), np.uint8)
    at += 4
    for channel in row:
        x = 0
        while x < width:
            n = data[at]
            if n > 128:  # a run of one value
                n -= 128
                channel[x : x + n] = data[at + 1]
                at += 2
            else:
                channel[x : x + n] = np.frombuffer(data, np.uint8, n, at + 1)
                at += 1 + n
            if n == 0:
                raise ValueError("an empty run")
            x += n
    return row, at


def read_hdr(path: str | Path) -> np.ndarray:
    """Reads a Radiance .hdr picture as ``(height, width, 3)`` float32 light.

    Raises:
        OSError: The file can't be opened.
        ValueError: It is not a .hdr picture stored top row first, or it is cut short.
    """
    data = Path(path).read_bytes()
    try:
        head, _, rest = data.partition(b"\n\n")
        size, _, _ = rest.partition(b"\n")
        up, height, across, width = size.split()
        if not head.startswith(b"#?") or (up, across) != (b"-Y", b"+X"):
            raise ValueError("no .hdr header")
        w, h = int(width), int(height)
        at = len(head) + 2 + len(size) + 1
        if data[at : at + 2] == b"\x02\x02" and 8 <= w < 32768:
            rows = []
            for _ in range(h):
                row, at = _unpack_row(data, at, w)
                rows.append(row.T)
            rgbe = np.stack(rows)
        else:
            rgbe = np.frombuffer(data, np.uint8, w * h * 4, at).reshape(h, w, 4)
    except (ValueError, IndexError) as error:
        raise ValueError(f"not a readable .hdr picture: {path!s} ({error})") from None
    scale = np.ldexp(1.0, rgbe[..., 3:].astype(int) - 136) * (rgbe[..., 3:] > 0)
    return (rgbe[..., :3] * scale).astype(np.float32)


def _shrunk(picture: np.ndarray, w: int, h: int) -> np.ndarray:
    """``picture`` averaged down to at most ``w`` x ``h`` (never blown up)."""
    for axis, size in ((0, h), (1, w)):
        have = picture.shape[axis]
        if have > size:
            starts = np.arange(size) * have // size
            counts = np.diff(np.append(starts, have))
            shape = [1, 1, 1]
            shape[axis] = size
            picture = np.add.reduceat(picture, starts, axis) / counts.reshape(shape)
    return picture


def _blurred(room: np.ndarray) -> np.ndarray:
    """The atlas: ``room`` as each of ``ROUGHNESSES`` mirrors it, then as a matt surface sees it.

    Every blur weighs a direction by its angle to the one looked at, which along a row of the
    room depends only on the turn between them: so each pair of rows is one circular
    convolution, done with an FFT.
    """
    _, sine = _directions(_BLUR_W, _BLUR_H)
    small = _shrunk(room, _BLUR_W, _BLUR_H)
    if small.shape[:2] != (_BLUR_H, _BLUR_W):  # a tiny picture: its nearest pixels
        rows = np.arange(_BLUR_H) * small.shape[0] // _BLUR_H
        small = small[rows][:, np.arange(_BLUR_W) * small.shape[1] // _BLUR_W]
    light = np.fft.rfft(small * sine[:, None, None], axis=1)
    height = np.cos(np.pi * (np.arange(_BLUR_H) + 0.5) / _BLUR_H)
    turn = np.cos(2 * np.pi * np.arange(_BLUR_W) / _BLUR_W)
    cosine = np.clip(
        np.multiply.outer(np.outer(sine, sine), turn) + np.outer(height, height)[..., None], -1, 1
    )
    facing = np.maximum(cosine, 0)
    layers = []
    for rough in (*ROUGHNESSES, None):
        if rough is None:
            weight = facing
        else:  # GGX, for a surface seen head on
            a2 = rough**4
            weight = facing * a2 / ((1 + cosine) / 2 * (a2 - 1) + 1) ** 2
        total = np.einsum("ijk,j->i", weight, sine)
        spread = np.fft.rfft(weight, axis=2)
        layer = np.fft.irfft(np.einsum("ijf,jfc->ifc", spread, light), _BLUR_W, axis=1)
        layers.append(np.maximum(layer / total[:, None, None], 0))
    return np.concatenate(layers)


def _rgba(light: np.ndarray) -> np.ndarray:
    return np.concatenate([light, np.ones((*light.shape[:2], 1))], -1).astype(np.float32)


def _brightness(room: np.ndarray) -> float:
    """The mean brightness of a room over all directions."""
    sine = _directions(*room.shape[1::-1])[1]
    return float((room @ (0.2126, 0.7152, 0.0722)).mean(1) @ sine / sine.sum())


@cache
def room(name: str) -> tuple[np.ndarray, np.ndarray]:
    """The room ``name`` ("studio", or the path of a .hdr picture): the room and its blurs.

    A picture is brought to the studio's mean brightness, so any of them lights a scene well.

    Raises:
        OSError: The picture can't be opened.
        ValueError: It isn't a .hdr picture, or has no light in it.
    """
    light = _studio()
    if name != "studio":
        picture = _shrunk(read_hdr(name), _ROOM_W, _ROOM_W // 2)
        mean = _brightness(picture)
        if not mean > 0:
            raise ValueError(f"the picture {name} is black: it has no light to give")
        light = picture * (_brightness(light) / mean)
    return _rgba(light), _rgba(_blurred(light))


class Room:
    """A room's two images on the GPU; a pipeline owner.

    Attributes:
        sharp: The room.
        soft: The atlas of its blurs.
    """

    __slots__ = ("_key", "sharp", "soft")

    def __init__(self, ctx, name: str) -> None:
        self._key = next_owner_key()
        self.sharp, self.soft = (
            ctx.image(a.shape[1::-1], "rgba32float", np.ascontiguousarray(a)) for a in room(name)
        )

    def samplers(self) -> list[dict]:
        """The two images as the realistic shader reads them (bindings 2 and 3)."""
        return [
            {
                "type": "sampler",
                "binding": binding,
                "image": image,
                "wrap_x": "repeat",
                "wrap_y": "clamp_to_edge",
            }
            for binding, image in ((2, self.sharp), (3, self.soft))
        ]


class DepthImage:
    """An image of depths, one number a pixel, that a pass draws and the shading reads.

    It is a pipeline owner, and a target of the scene pipelines, like ``_SceneImages``.

    Attributes:
        size: Its size in pixels.
        colour: The depths, ``empty`` where nothing was drawn.
        depth: The depth buffer of the pass itself.
    """

    __slots__ = ("_key", "colour", "depth", "size")

    def __init__(self, ctx, size: tuple[int, int], empty: float = 1.0) -> None:
        self._key = next_owner_key()
        self.size = size
        self.colour = ctx.image(size, "r32float")
        self.depth = ctx.image(size, "depth24plus")
        self.colour.clear_value = empty
        self.depth.clear_value = 1.0

    def clear(self) -> None:
        self.colour.clear()
        self.depth.clear()

    def sampler(self, binding: int) -> dict:
        """The depths as a shader reads them: never blended between pixels."""
        return {
            "type": "sampler",
            "binding": binding,
            "image": self.colour,
            "min_filter": "nearest",
            "mag_filter": "nearest",
            "wrap_x": "clamp_to_edge",
            "wrap_y": "clamp_to_edge",
        }


# The programs that draw a scene's shapes. A Look's key starts with one, so that every Look of
# a program shares its template (0 and below are nobody's owner key).
REALISTIC, PLAIN, DEPTH, HIDE = 0, -1, -2, -3


class Look:
    """How a scene's shapes are shaded, besides their own colour; a pipeline-cache shader part.

    None stands for the plain light without shadows.

    Attributes:
        program: ``REALISTIC``, ``PLAIN`` (the plain light, with shadows) or ``DEPTH`` (a pass
            that draws depths) or ``HIDE`` (the same into the scene's own depth buffer, so that
            what is behind something is not lit).
        room: The Room that lights them, or None.
        shadow: The DepthImage seen from the light, or None for no shadows.
        ahead: The DepthImage of what is ahead of the camera, for the corners, or None.
        slots: The TextureSlots of a material's ``Maps``, rough and bump, each a slot or None.
    """

    __slots__ = ("_key", "ahead", "program", "room", "shadow", "slots")

    def __init__(
        self,
        program: int,
        room: Room | None,
        shadow: DepthImage | None,
        ahead: DepthImage | None = None,
        maps: Maps | None = None,
    ) -> None:
        self.program = program
        self.room = room
        self.shadow = shadow
        self.ahead = ahead
        self.slots = tuple(None if t is None else t._slot for t in maps[:2]) if maps else ()
        self._key = (
            program,
            0 if room is None else room._key,
            0 if shadow is None else shadow._key,
            0 if ahead is None else ahead._key,
            *(0 if slot is None else slot._key for slot in self.slots),
        )


DEPTH_LOOK = Look(DEPTH, None, None)
HIDE_LOOK = Look(HIDE, None, None)


# --- what the light sees ----------------------------------------------------------------

SHADOW_PIXELS = 2048
# The tangent of the light's half angle at shadow=1: a lamp a quarter as wide as it is far.
_SOFTEST = 0.25


class ShadowView(NamedTuple):
    """Where the shadow map looks from: what shadow.glsl and the pass that draws it need.

    Attributes:
        matrix: World space to the map's clip space, 16 floats in column-major order.
        size: The map's half width and depth in world units, and the light's size.
    """

    matrix: tuple[float, ...]
    size: tuple[float, float, float]


def bounds_in(axes: np.ndarray, models: np.ndarray, centre, half) -> tuple[np.ndarray, np.ndarray]:
    """The boxes ``centre`` +- ``half``, moved by each of ``models``, along three axes.

    Args:
        axes: Three unit vectors, one a row.
        models: ``(n, 16)`` column-major matrices.
        centre: The box's centre before the model, ``half`` its half sizes.

    Returns:
        ``(centres, halves)``, both ``(n, 3)``, along the axes.
    """
    m = models.reshape(-1, 4, 4)
    turned = m[:, :3, :3] @ axes.T  # (n, column, axis)
    middles = m[:, 3, :3] @ axes.T + np.einsum("j,njk->nk", np.asarray(centre, float), turned)
    return middles, np.einsum("j,njk->nk", np.asarray(half, float), abs(turned))


def shadow_view(light, corners: np.ndarray, boxes) -> ShadowView | None:
    """The tightest square view from ``light`` of what the camera sees.

    Broad flat things, a floor or a wall more than ten times as wide as all the rest, don't
    count: they are drawn into the map, but it doesn't stretch to their far ends.

    Args:
        light: A Light with a ``shadow``.
        corners: The camera's view as eight world points, the near four and then the far four.
        boxes: ``(models, centre, half)`` of each run of shapes, as ``bounds_in`` takes them.

    Returns:
        The ShadowView, or None when there is nothing to see.
    """
    ahead = np.array(light.direction, float)
    side = np.cross(ahead, [0.0, 1.0, 0.0] if abs(ahead[1]) < 0.99 else [1.0, 0.0, 0.0])
    side /= np.linalg.norm(side)
    axes = np.stack([side, np.cross(side, ahead), ahead])
    found = [bounds_in(axes, *box) for box in boxes]
    if not found:
        return None
    middle = np.concatenate([m for m, _ in found])
    half = np.concatenate([h for _, h in found])
    good = np.isfinite(middle).all(1) & np.isfinite(half).all(1)
    middle, half = middle[good], half[good]
    if not len(middle):
        return None
    low, high = middle - half, middle + half
    near, far = low[:, 2].min(), high[:, 2].max()

    order = half[:, :2].max(1).argsort()
    lows = np.minimum.accumulate(low[order, :2])
    highs = np.maximum.accumulate(high[order, :2])
    widths = (highs - lows).max(1)
    keep = len(order)
    for k in range(len(order) - 1, max(len(order) - 9, 0), -1):  # the few largest at most
        if widths[k - 1] * 10 < widths[keep - 1]:
            keep = k
    low2, high2 = lows[keep - 1], highs[keep - 1]

    # Of the camera's view, only as deep as those shapes reach.
    kept = order[:keep]
    rays = corners[4:] - corners[:4]
    line = rays.mean(0)
    length = np.linalg.norm(line)
    if length > 0:
        line /= length
        start = corners[:4].mean(0)
        points = middle[kept] @ axes
        radius = np.linalg.norm(half[kept], axis=1)
        depth = float(((points - start) @ line + radius).max()) / length
        seen = np.concatenate([corners[:4], corners[:4] + rays * min(max(depth, 1e-3), 1.0)])
        seen = seen @ axes.T
        low2 = np.maximum(low2, seen[:, :2].min(0))
        high2 = np.minimum(high2, seen[:, :2].max(0))
        if (high2 <= low2).any():
            return None  # nothing in view
    reach = float((high2 - low2).max()) * 0.5 * 1.08
    if not reach > 0:
        return None
    # In steps, or the edges of still shadows would crawl as something else moves.
    reach = 2.0 ** (np.ceil(np.log2(reach) * 4) / 4)
    texel = 2 * reach / SHADOW_PIXELS
    x, y = np.round((low2 + high2) * 0.5 / texel) * texel
    pad = (far - near) * 0.02 + texel
    near, far = near - pad, far + pad
    m = np.zeros((4, 4))
    m[0, :3], m[0, 3] = axes[0] / reach, -x / reach
    m[1, :3], m[1, 3] = axes[1] / reach, -y / reach
    m[2, :3], m[2, 3] = axes[2] * 2 / (far - near), -(far + near) / (far - near)
    m[3, 3] = 1.0
    size = (float(reach), float(far - near), max(light.shadow, 0.0) * _SOFTEST)
    return ShadowView(tuple(m.T.ravel().tolist()), size)


def view_corners(view_projection) -> np.ndarray:
    """The eight world points at the corners of a camera's view, the near four first."""
    inverse = np.linalg.inv(np.array(view_projection, float).reshape(4, 4))
    ndc = [[x, y, z, 1] for z in (-1, 1) for y in (-1, 1) for x in (-1, 1)]
    p = np.array(ndc, float) @ inverse
    return p[:, :3] / p[:, 3:]
