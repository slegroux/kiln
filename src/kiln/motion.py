"""Where things moved: ``kiln.Motion`` turns a camera's pictures into a mask of movement."""

from __future__ import annotations

import numpy as np

from kiln import _state, utils
from kiln.graphics.texture import Texture, TextureFormat
from kiln.video import Video, Webcam

_LUMA = np.array([0.299, 0.587, 0.114], np.float32) / 255
_THRESHOLD = 0.02  # the smoothed brightness change that counts as motion (sensor noise is ~0.01)
_CONTRAST = 8.0  # the mask is 1 where the smoothed change is _THRESHOLD + 1/_CONTRAST or more
_LIGHT_JUMP = 0.03  # a change of the mean brightness this big in one picture is a light, not motion
_STALE = 0.5  # seconds without a new picture before the mask is dropped
_BLACK = 0.02  # a picture whose brightest cell is below this is black
_BLACK_SECONDS = 1.0  # only black for this long from the first picture: the source is blind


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
                if self.motion.blind:         # a closed shutter, or no permission
                    ...

    Read it every frame: it takes the source's newest picture (``Webcam`` or ``Video``)
    once per clock frame, so a frame in which it is not read loses that picture's change.
    It works on the picture shrunk to ``size``, which is cheap (well under a millisecond
    for a 1280 x 720 camera), in these steps:

    1. The picture is cropped from the middle to the shape of ``size``, shrunk and made
       grey, and mirrored, as a mirror shows it (wave your right hand: the mask is on the
       right). ``mirror=False`` keeps it as the camera sees it.
    2. The brightness change since the last picture is taken in absolute value, and faded
       over ``smoothing`` seconds, so a movement rises and falls instead of flickering
       with the camera's noise.
    3. What is past a threshold is the movement, scaled to 0 to 1 and blurred.

    A picture whose mean brightness jumps (a lamp switched on) counts as no change, and
    a source that sends no new picture for half a second is read as still. Needs the
    "video" extra only for the source, never for ``Motion`` itself.

    Args:
        source: The ``Webcam`` or ``Video`` to watch.
        size: The mask's size, (width, height) in cells; its shape also sets how the
            picture is cropped. The default is 144 x 90, the shape of the pool in
            ``examples/33_ripple_pool.py``.
        mirror: Flip the picture left to right.
        smoothing: Seconds a movement takes to fade away. Longer is calmer.

    Attributes:
        size: The mask's (width, height).
        mirror: Whether the picture is mirrored.
        smoothing: The fade time, in seconds.

    Raises:
        ValueError: ``size`` is not two integers of at least 2, or ``smoothing`` is not
            above 0.
    """

    def __init__(
        self,
        source: Video | Webcam,
        size: tuple[int, int] = (144, 90),
        *,
        mirror: bool = True,
        smoothing: float = 0.1,
    ) -> None:
        if len(size) != 2 or min(size) < 2:
            raise ValueError(
                f"Motion: size is (width, height), at least 2 cells each, got {size!r}"
            )
        if not smoothing > 0:
            raise ValueError(f"Motion: smoothing is a time above 0 seconds, got {smoothing!r}")
        self._source = source
        self.size = (int(size[0]), int(size[1]))
        self.mirror = mirror
        self.smoothing = float(smoothing)
        self._texture = Texture(format=TextureFormat.RGBA32F)
        self._frame: tuple[int, int] | None = None  # (run, clock frame) it last read the source in
        self._new_at: tuple[int, int] | None = None  # ...and the one the mask last changed in
        self._version = self._uploaded = 0
        self._reset()

    def _reset(self) -> None:
        w, h = self.size
        self._prev: np.ndarray | None = None
        self._mean = 0.0
        self._time = 0.0
        self._smooth = np.zeros((h, w), np.float32)
        self._first: float | None = None
        self._lit = False
        self._set_mask(np.zeros((h, w), np.float32))

    def _set_mask(self, mask: np.ndarray) -> None:
        mask.flags.writeable = False
        self._mask = mask
        self._version += 1

    def _shrink(self, rgba: np.ndarray) -> np.ndarray:
        """The picture's brightness, 0 to 1, as (height, width) cells: 2 x 2 samples each."""
        w, h = self.size
        ph, pw = rgba.shape[:2]
        ch, cw = min(ph, round(pw * h / w)), min(pw, round(ph * w / h))
        y0, x0 = (ph - ch) // 2, (pw - cw) // 2
        ys = y0 + ((np.arange(2 * h) + 0.5) * ch / (2 * h)).astype(np.intp)
        xs = x0 + ((np.arange(2 * w) + 0.5) * cw / (2 * w)).astype(np.intp)
        pixels = np.ascontiguousarray(rgba).view(np.uint32)[..., 0]  # a pixel in one gather
        taken = pixels[ys[:, None], xs[:: -1 if self.mirror else 1]].view(np.uint8)
        grey = taken.reshape(2 * h, 2 * w, 4)[..., :3] @ _LUMA
        return grey.reshape(h, 2, w, 2).mean(axis=(1, 3))

    def _advance(self, rgba: np.ndarray, now: float) -> None:
        """Takes the source's next picture, at time ``now`` in seconds."""
        grey = self._shrink(rgba)
        mean = float(grey.mean())
        if self._first is None:
            self._first = now
        self._lit = self._lit or float(grey.max()) > _BLACK
        if self._prev is not None:
            moved = np.abs(grey - self._prev)
            if abs(mean - self._mean) > _LIGHT_JUMP:
                moved[:] = 0.0
            fade = np.exp(-max(now - self._time, 0.0) / self.smoothing)
            self._smooth = self._smooth * fade + moved * (1.0 - fade)
            mask = np.clip((self._smooth - _THRESHOLD) * _CONTRAST, 0.0, 1.0)
            self._set_mask(_blur(_blur(mask)).astype(np.float32))
        self._prev, self._mean, self._time = grey, mean, now

    def _sync(self) -> None:
        """Reads the source's newest picture, once per clock frame (main thread)."""
        here = (_state.run_id, _state.frame_num)
        if self._frame == here:
            return
        now = utils.clock.time
        source = self._source
        if source.new_frame and source.pixels.size:  # a source that fails raises here, every time
            self._advance(source.pixels, now)
            self._new_at = here
        elif self._prev is not None and now - self._time > _STALE:  # it froze
            self._prev = None
            self._smooth = np.zeros_like(self._smooth)
            self._set_mask(np.zeros_like(self._mask))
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
        """Whether the mask changed in this clock frame (a new picture came in)."""
        self._sync()
        return self._new_at == self._frame

    @property
    def texture(self) -> Texture:
        """The mask as a float texture, the mask in its red channel, for a shader.

        Uploaded on first use in each frame the mask changed in, so it costs nothing when
        the picture hasn't.
        """
        self._sync()
        if self._uploaded != self._version:
            self._texture.upload(self._mask)
            self._uploaded = self._version
        return self._texture

    @property
    def blind(self) -> bool:
        """True when the source has sent only black pictures for its first second.

        What a denied camera permission, a closed privacy shutter or a covered lens gives:
        ``Webcam`` warns, and the mask would stay empty. A source that has shown any light
        is never blind.
        """
        self._sync()
        seen = self._first is not None and self._time - self._first >= _BLACK_SECONDS
        return seen and not self._lit


__all__ = ["Motion"]
