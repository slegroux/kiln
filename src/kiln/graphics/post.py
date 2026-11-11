"""Post effects: ``kiln.window.fx = [kiln.Bloom()]`` processes the finished frame.

The renderer draws the frame into its target as always. When ``window.fx`` holds effects, it
then runs them in list order on that image, each reading the one before and writing an
image of its own, and the last one's image is what ``present``, ``read_pixels`` and the Gui
overlay's copy start from (see "Post effects" in renderer.py). With the list empty (the
default) no ``PostChain`` exists: no images, no pipelines, no passes.

A ``PostChain`` owns the images and pipelines of the passes, made on the first run and
dropped when the list is emptied or the window's target is replaced. Its images are sized
from the target's, which only grows in steps, and a frame uses their ``pixel_size`` corner,
so resizing within the target rebuilds nothing. Every GL object is here and in the
renderer: ``Bloom`` is plain settings that the chain reads when it runs.

Bloom
-----

Threshold, blur and add back, in float images so the glow is not rounded to 8 bits:

1. The frame is thresholded and halved in one pass: each texel of the half-size image is
   the mean of the 2 x 2 block it covers, after each texel keeps only its part above the
   threshold (``c * clamp((luma - t) / (1 - t), 0, 1)``, luma Rec. 709).
2. It is halved again until the blur's standard deviation, ``radius`` in pixels over
   ``2 ** n``, is between about 1.4 and 2.8 texels (``n`` from 1 to 5), by the same mean.
3. A Gaussian blur of that deviation runs along x, then y, with edge texels repeated.
4. The frame plus ``strength`` times the glow, read back at full size with bilinear
   filtering, is the result.
"""

import math
import struct
from collections.abc import Iterable
from pathlib import Path

_SHADER_DIR = Path(__file__).parent / "shaders"

# Bloom halves the frame at least once and at most this many times.
_MAX_HALVINGS = 5
# The blur's deviation is brought to between about 1.4 and 2.8 texels; its taps reach 3 sigma.
_TARGET_SIGMA = 2.0
_REACH_SIGMAS = 3.0


class Bloom:
    """A glow around the bright parts of the frame: put it in ``kiln.window.fx``.

        kiln.window.fx = [kiln.Bloom(threshold=0.6, radius=14, strength=0.8)]

    The frame is thresholded (only the part of each colour brighter than ``threshold`` is
    kept), blurred by ``radius``, and added back, scaled by ``strength``. The glow is
    soft: a pixel just over the threshold adds almost nothing, and white adds its full
    colour. The frame is 8-bit, so a colour cannot be brighter than white; the glow can
    still add to it, so light that overlaps (additive blends) glows more than light that
    does not.

    The blur works on the frame's 8-bit values as they are (gamma space, not linear light)
    and ``threshold`` is compared with each pixel's luminance, which weighs green most and
    blue least. A saturated blue (luminance 0.07) is far under the default 0.7 and barely
    glows; lower ``threshold``, or use lighter colours, to make it.

    All three are plain attributes, to change at any time (a canvas that is not redrawn
    shows the new glow on the next frame). The Gui's panels draw after the effects and are
    not bloomed. With a window background that is not opaque the glow adds to the frame's
    alpha too (by the Porter-Duff "plus": alpha grows by the glow's brightest channel, up to
    1), so it shows over a transparent window.

    Args:
        threshold: The brightness (luminance, 0 to 1) where the glow starts.
        radius: How far the glow spreads: the standard deviation of the blur, in points
            (so the look is the same on a Retina display), above 0.
        strength: How much glow is added, 0 or more (1 adds the blurred bright part at
            full strength).

    Attributes:
        threshold: As above; 0 to 1.
        radius: As above; above 0.
        strength: As above; 0 or more.

    Raises:
        ValueError: A value is NaN, ``threshold`` is outside 0 to 1, ``radius`` is not above
            0 or ``strength`` is negative.

    See also: ``Window.fx``.
    """

    def __init__(self, threshold: float = 0.7, radius: float = 12.0, strength: float = 0.6) -> None:
        self.threshold = threshold
        self.radius = radius
        self.strength = strength

    @property
    def threshold(self) -> float:
        """Where the glow starts, as a luminance from 0 to 1."""
        return self._threshold

    @threshold.setter
    def threshold(self, value: float) -> None:
        value = float(value)
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"Bloom threshold must be from 0 to 1, got {value}")
        self._threshold = value

    @property
    def radius(self) -> float:
        """The blur's standard deviation in points; above 0."""
        return self._radius

    @radius.setter
    def radius(self, value: float) -> None:
        value = float(value)
        if not value > 0.0:
            raise ValueError(f"Bloom radius must be above 0, got {value}")
        self._radius = value

    @property
    def strength(self) -> float:
        """How much glow is added; 0 or more."""
        return self._strength

    @strength.setter
    def strength(self, value: float) -> None:
        value = float(value)
        if not value >= 0.0:
            raise ValueError(f"Bloom strength must be 0 or more, got {value}")
        self._strength = value

    def __repr__(self) -> str:
        return f"Bloom(threshold={self.threshold}, radius={self.radius}, strength={self.strength})"


def check_effects(value: object) -> list:
    """Returns ``value`` as a new list of effects, or raises the error ``fx = value`` shows."""
    if isinstance(value, (str, bytes)) or not isinstance(value, Iterable):
        raise TypeError(f"fx takes a list of effects such as [kiln.Bloom()], got {value!r}")
    effects = list(value)
    for effect in effects:
        if not isinstance(effect, Bloom):
            raise TypeError(f"fx takes effects (Bloom), got {effect!r}")
    if len({id(e) for e in effects}) != len(effects):
        raise ValueError("an effect can only appear once in an fx list")
    return effects


def _halved(size: tuple[int, int]) -> tuple[int, int]:
    return (size[0] + 1) // 2, (size[1] + 1) // 2


class PostChain:
    """The images and pipelines the effects of ``fx`` run with; see the module docstring.

    Args:
        ctx: The zengl context.
        vertex_shader: The full-screen triangle's vertex shader, source text.
        target: The window's target image, which the frame is read from and which the
            chain's own images are sized by.
    """

    def __init__(self, ctx, vertex_shader: str, target) -> None:
        self.ctx = ctx
        self.target = target
        self._vertex = vertex_shader
        self._images = {}  # name -> zengl image
        self._pipelines = {}  # (shader, destination name, source names) -> pipeline
        self._used_images: set[str] = set()  # those the current run touched
        self._used_pipelines: set[tuple] = set()
        self.runs = 0  # how many times the effects have run

    def release(self) -> None:
        """Releases every image and pipeline; a later ``run`` makes them again."""
        for pipeline in self._pipelines.values():
            self.ctx.release(pipeline)
        for image in self._images.values():
            self.ctx.release(image)
        self._pipelines.clear()
        self._images.clear()

    def run(self, effects: list, pixel_size: tuple[int, int], ratio: float):
        """Runs ``effects`` in order over the target's ``pixel_size`` corner.

        Args:
            effects: The ``fx`` list; not empty.
            pixel_size: The frame's size in pixels.
            ratio: Pixels per point.

        Returns:
            The image holding the result in its ``pixel_size`` corner.
        """
        self.runs += 1
        self._used_images.clear()
        self._used_pipelines.clear()
        source, source_name = self.target, "target"
        for i, effect in enumerate(effects):
            name = f"out{i % 2}"
            out = self._image(name, self.target.size, "rgba8unorm")
            self._bloom(effect, source, source_name, out, name, pixel_size, ratio)
            source, source_name = out, name
        self._release_unused()
        return source

    def _release_unused(self) -> None:
        """Releases what the last run did not use: levels of a larger radius, an extra output.

        A pipeline that was not used is released with the image it was not used for, before it.
        """
        for key in [k for k in self._pipelines if k not in self._used_pipelines]:
            self.ctx.release(self._pipelines.pop(key))
        for name in [n for n in self._images if n not in self._used_images]:
            self.ctx.release(self._images.pop(name))

    def _image(self, name: str, size: tuple[int, int], fmt: str):
        self._used_images.add(name)
        image = self._images.get(name)
        if image is None:
            image = self._images[name] = self.ctx.image(size, fmt)
        return image

    def _bloom(self, bloom, frame, frame_name, out, out_name, pixel_size, ratio) -> None:
        sigma = max(bloom.radius * ratio, 0.5)
        halvings = min(max(round(math.log2(sigma / _TARGET_SIGMA)), 1), _MAX_HALVINGS)
        sigma /= 2**halvings
        # Level k is the frame halved k times; level_size is its drawn corner's size.
        size, level_size = pixel_size, [pixel_size]
        for k in range(1, halvings + 1):
            size = _halved(size)
            level_size.append(size)
            source = frame if k == 1 else self._level(k - 1)
            self._pass(
                "post_down",
                f"level{k}",
                self._level(k),
                size,
                {"kiln_src": (frame_name if k == 1 else f"level{k - 1}", source, False)},
                kiln_src_size=level_size[k - 1],
                kiln_bright=int(k == 1),
                kiln_threshold=bloom.threshold,
            )
        reach = math.ceil(_REACH_SIGMAS * sigma)
        for axis, src, dst in (((1, 0), "level", "blur"), ((0, 1), "blur", "level")):
            src_name, dst_name = f"{src}{halvings}", f"{dst}{halvings}"
            self._pass(
                "post_blur",
                dst_name,
                self._level(halvings, dst),
                size,
                {"kiln_src": (src_name, self._level(halvings, src), False)},
                kiln_src_size=size,
                kiln_axis=axis,
                kiln_reach=reach,
                kiln_sigma=sigma,
            )
        self._pass(
            "post_bloom",
            out_name,
            out,
            pixel_size,
            {
                "kiln_frame": (frame_name, frame, False),
                "kiln_glow": (f"level{halvings}", self._level(halvings), True),
            },
            kiln_glow_size=(float(size[0]), float(size[1])),
            kiln_scale=float(2**halvings),
            kiln_strength=bloom.strength,
        )

    def _level(self, k: int, kind: str = "level"):
        """The float image ``kind`` ("level" or "blur") of the frame halved ``k`` times."""
        w, h = self.target.size
        for _ in range(k):
            w, h = _halved((w, h))
        return self._image(f"{kind}{k}", (w, h), "rgba16float")

    def _pass(self, shader: str, dst_name: str, dst, region, samplers: dict, **uniforms) -> None:
        """Renders ``shader`` over ``region`` (the corner of ``dst``) with these inputs.

        Args:
            shader: The fragment shader's file stem in ``shaders/``.
            dst_name: A name for ``dst``, to key the pipeline by.
            dst: The image written.
            region: The corner of ``dst`` drawn, in texels.
            samplers: Uniform name -> (image name, image, filtered).
            **uniforms: The shader's other uniforms.
        """
        key = (shader, dst_name, tuple(name for name, _, _ in samplers.values()))
        self._used_pipelines.add(key)
        pipeline = self._pipelines.get(key)
        if pipeline is None:
            pipeline = self._pipelines[key] = self.ctx.pipeline(
                vertex_shader=self._vertex,
                fragment_shader=(_SHADER_DIR / f"{shader}.frag").read_text(),
                layout=[{"name": n, "binding": i} for i, n in enumerate(samplers)],
                resources=[
                    {
                        "type": "sampler",
                        "binding": i,
                        "image": image,
                        "min_filter": "linear" if filtered else "nearest",
                        "mag_filter": "linear" if filtered else "nearest",
                        "wrap_x": "clamp_to_edge",
                        "wrap_y": "clamp_to_edge",
                    }
                    for i, (_, image, filtered) in enumerate(samplers.values())
                ],
                uniforms=uniforms,
                framebuffer=[dst],
                viewport=(0, 0, *region),
                topology="triangles",
                vertex_count=3,
            )
        pipeline.viewport = (0, 0, *region)
        for name, value in uniforms.items():
            values = value if isinstance(value, tuple) else (value,)
            code = "f" if isinstance(values[0], float) else "i"
            pipeline.uniforms[name][:] = struct.pack(f"{len(values)}{code}", *values)
        pipeline.render()


__all__ = ["Bloom", "PostChain", "check_effects"]
