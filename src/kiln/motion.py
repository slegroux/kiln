"""Where things moved: ``kiln.Motion`` turns a camera's pictures into a mask of movement."""

from __future__ import annotations

import math
import operator

import numpy as np

from kiln import _state, utils
from kiln.graphics.texture import Texture, TextureFormat
from kiln.video import Video, Webcam

_LUMA = np.array([0.299, 0.587, 0.114], np.float32) / 255
_THRESHOLD = 0.02  # the smoothed brightness change that counts as motion (sensor noise is ~0.01)
_CONTRAST = 8.0  # the mask is 1 where the smoothed change is _THRESHOLD + 1/_CONTRAST or more
_LIGHT_JUMP = 0.03  # a change of the mean brightness this big in one picture is a light, not motion
_STALE = 0.5  # seconds without a new picture before the mask is dropped


def _blur(a: np.ndarray) -> np.ndarray:
    """A 3 x 3 binomial blur, the edges kept."""
    p = np.pad(a, 1, mode="edge")
    a = (p[:-2] + 2 * p[1:-1] + p[2:]) / 4
    return (a[:, :-2] + 2 * a[:, 1:-1] + a[:, 2:]) / 4


class Motion:
    """A mask of where things moved in a camera's (or a movie's) pictures.

    ``mask`` is a small numpy array, 0 where the picture was still and up to 1 where it
    changed, and ``texture`` holds the same numbers for a shader:

        class Sketch(kiln.App):
            def setup(self):
                self.camera = kiln.Webcam()
                self.motion = kiln.Motion(self.camera)

            def update(self):
                moved = self.motion.mask      # (90, 144) floats, 0 to 1; a person waving is ~1

    Like ``Webcam.pixels``, it is up to date on first use in each frame: it takes the
    source's newest picture then, whoever else has read it, so there is nothing to call.
    Read it in the frames you use it: after a pause of more than half a second without a
    new picture or a read, it starts again from the next picture instead of reporting
    everything that changed meanwhile. It works on the picture shrunk to ``size``, which
    is cheap (well under a millisecond for a 1280 x 720 camera), in these steps:

    1. The picture is cropped from the middle to the shape of ``size``, shrunk and made
       grey, and mirrored, as a mirror shows it (wave your right hand: the mask is on the
       right). ``mirror=False`` keeps it as the camera sees it.
    2. The brightness change since the last picture is taken in absolute value, and faded
       over ``smoothing`` seconds, so a movement rises and falls instead of flickering
       with the camera's noise.
    3. What is past a threshold is the movement, scaled to 0 to 1 and blurred.

    A picture whose mean brightness jumps (a lamp switched on) counts as no change, and
    a source that sends no new picture for half a second is read as still. Needs the
    "video" extra only for the source, never for ``Motion`` itself. For a camera that sends
    only black (no permission), see ``Webcam.blind``.

    Args:
        source: The ``Webcam`` or ``Video`` to watch.
        size: The mask's size, (width, height) in cells, two integers of at least 2; its
            shape also sets how the picture is cropped. The default is 144 x 90, the shape
            of the pool in ``examples/33_ripple_pool.py``.
        mirror: Flip the picture left to right.
        smoothing: Seconds a movement takes to fade away, above 0. Longer is calmer.

    Attributes:
        size: The mask's (width, height); read-only.
        mirror: Whether the picture is mirrored; read-only.
        smoothing: The fade time, in seconds; it may be changed, to a number above 0.

    Raises:
        ValueError: ``size`` is not two integers of at least 2, or ``smoothing`` is not
            a number above 0.

    See also: ``Webcam``, ``Video``, ``Image``.
    """

    def __init__(
        self,
        source: Video | Webcam,
        size: tuple[int, int] = (144, 90),
        *,
        mirror: bool = True,
        smoothing: float = 0.1,
    ) -> None:
        try:
            width, height = (operator.index(n) for n in size)
        except (TypeError, ValueError):
            width = height = 0
        if min(width, height) < 2:
            raise ValueError(
                f"Motion: size is (width, height), two integers of 2 or more, got {size!r}"
            )
        self._source = source
        self._size = (width, height)
        self._mirror = bool(mirror)
        self.smoothing = smoothing
        self._texture = Texture(format=TextureFormat.RGBA32F)
        self._frame: tuple[int, int] | None = None  # (run, clock frame) it last read the source in
        self._new_at: tuple[int, int] | None = None  # ...and the one it last took a picture in
        self._seen: np.ndarray | None = None  # the picture it last took
        self._version = self._uploaded = 0
        self._calm()

    @property
    def size(self) -> tuple[int, int]:
        """The mask's (width, height) in cells."""
        return self._size

    @property
    def mirror(self) -> bool:
        """Whether the picture is mirrored, as a mirror shows it."""
        return self._mirror

    @property
    def smoothing(self) -> float:
        """Seconds a movement takes to fade away."""
        return self._smoothing

    @smoothing.setter
    def smoothing(self, seconds: float) -> None:
        if not (isinstance(seconds, (int, float)) and 0 < seconds < math.inf):
            raise ValueError(f"Motion: smoothing is a time above 0 seconds, got {seconds!r}")
        self._smoothing = float(seconds)

    def _calm(self) -> None:
        """Forgets the pictures and what moved: the mask is all zeros until two more come."""
        w, h = self._size
        self._prev: np.ndarray | None = None
        self._mean = 0.0
        self._time = 0.0
        self._smooth = np.zeros((h, w), np.float32)
        self._set_mask(np.zeros((h, w), np.float32))

    def _set_mask(self, mask: np.ndarray) -> None:
        mask.flags.writeable = False
        self._mask = mask
        self._version += 1

    def _shrink(self, rgba: np.ndarray) -> np.ndarray:
        """The picture's brightness, 0 to 1, as (height, width) cells: 2 x 2 samples each."""
        w, h = self._size
        ph, pw = rgba.shape[:2]
        ch, cw = min(ph, round(pw * h / w)), min(pw, round(ph * w / h))
        y0, x0 = (ph - ch) // 2, (pw - cw) // 2
        ys = y0 + ((np.arange(2 * h) + 0.5) * ch / (2 * h)).astype(np.intp)
        xs = x0 + ((np.arange(2 * w) + 0.5) * cw / (2 * w)).astype(np.intp)
        pixels = np.ascontiguousarray(rgba).view(np.uint32)[..., 0]  # a pixel in one gather
        taken = pixels[ys[:, None], xs[:: -1 if self._mirror else 1]].view(np.uint8)
        grey = taken.reshape(2 * h, 2 * w, 4)[..., :3] @ _LUMA
        return grey.reshape(h, 2, w, 2).mean(axis=(1, 3))

    def _advance(self, rgba: np.ndarray, now: float) -> None:
        """Takes the source's next picture, at time ``now`` in seconds."""
        if self._prev is not None and now - self._time > _STALE:
            self._calm()  # a long pause: not a movement, so start again from this picture
        grey = self._shrink(rgba)
        mean = float(grey.mean())
        if self._prev is not None:
            moved = np.abs(grey - self._prev)
            if abs(mean - self._mean) > _LIGHT_JUMP:
                moved[:] = 0.0
            fade = np.float32(np.exp(-max(now - self._time, 0.0) / self._smoothing))
            self._smooth = self._smooth * fade + moved * (np.float32(1.0) - fade)
            mask = np.clip((self._smooth - _THRESHOLD) * _CONTRAST, 0.0, 1.0)
            self._set_mask(_blur(_blur(mask)).astype(np.float32))
        self._prev, self._mean, self._time = grey, mean, now

    def _sync(self) -> None:
        """Takes the source's newest picture, once per clock frame (main thread)."""
        here = (_state.run_id, _state.frame_num)
        if self._frame == here:
            return
        if (
            self._frame is not None and self._frame[0] != here[0]
        ):  # a new run: the old pictures are gone
            self._seen = None
            self._calm()
        now = utils.clock.time
        pixels = self._source.pixels  # a source that fails raises here, every time
        if pixels.size and pixels is not self._seen:  # a picture it hasn't taken, whoever read it
            self._seen = pixels
            self._advance(pixels, now)
            self._new_at = here
        elif self._prev is not None and now - self._time > _STALE:  # it froze
            self._calm()
        self._frame = here

    @property
    def mask(self) -> np.ndarray:
        """Where things moved: a read-only (height, width) float32 array, 0 to 1.

        All zeros until two pictures have come, and while the source is still.
        """
        self._sync()
        return self._mask

    @property
    def new_frame(self) -> bool:
        """Whether a new picture was taken in this clock frame, so the mask has changed.

        The mask also changes, to zeros, when the source freezes; that is not a new picture.
        """
        self._sync()
        return self._new_at == self._frame

    @property
    def texture(self) -> Texture:
        """The mask as a float texture, the mask in its red channel, for a shader.

        Uploaded on first use in each frame the mask changed in (and again in a new window),
        so it costs nothing when the picture hasn't changed.
        """
        self._sync()
        if self._uploaded != self._version or self._texture._renderer is not _state.renderer:
            self._texture.upload(self._mask)
            self._uploaded = self._version
        return self._texture


__all__ = ["Motion"]
