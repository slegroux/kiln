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
from typing import NamedTuple

import numpy as np

# The roughnesses the room is blurred for; realistic.frag blends between them.
ROUGHNESSES = (0.12, 0.25, 0.4, 0.6, 0.8, 1.0)
_BLUR_W, _BLUR_H = 128, 64
_ROOM_W = 1024  # a picture wider than this is averaged down to it


class Surface(NamedTuple):
    """How a 3D shape reflects light under an environment (``kiln.material`` makes one).

    Attributes:
        metal: 0 for anything that is not metal, 1 for metal.
        rough: 0 for a mirror's polish, 1 for chalk.
    """

    metal: float
    rough: float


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

    def __init__(self, ctx, name: str, key: int) -> None:
        self._key = key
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


class Look:
    """What a realistic draw's pipeline bakes in besides its shape; a pipeline-cache shader part.

    Attributes:
        room: The Room that lights it.
    """

    __slots__ = ("_key", "room")

    def __init__(self, room: Room) -> None:
        self.room = room
        self._key = (0, room._key)  # 0: the one program every look shares
