"""Post effects: ``kiln.window.fx = [kiln.Bloom(), kiln.Trails()]`` processes the finished frame.

The renderer draws the frame into its target as always. When ``window.fx`` holds effects, it
then runs them in list order on that image, each reading the one before and writing an
image of its own, and the last one's image is what ``present``, ``read_pixels`` and the Gui
overlay's copy start from (see "Post effects" in renderer.py). With the list empty (the
default) no ``PostChain`` exists: no images, no pipelines, no passes.

A ``Shader`` in the list is an effect of the user's own: its ``shade`` runs over the frame, one
full-screen pass (``Renderer2D.shade_frame``, with the pipelines in the renderer's cache).
It may read the time, the mouse or a texture that changed, so it runs again every frame.

A ``PostChain`` owns the images and pipelines of the passes, made on the first run and
dropped when the list is emptied or the window's target is replaced. Its images are sized
from the target's, which only grows in steps, and a frame uses their ``pixel_size`` corner,
so resizing within the target rebuilds nothing. Every GL object is here and in the
renderer: ``Bloom`` and ``Trails`` are plain settings that the chain reads when it runs.

An effect has ``settings`` (a tuple of its values, which the renderer compares to see that one
changed) and ``stateful``. A stateless effect (``Bloom``) is a function of the image before it,
so a frame that did not change need not run it again. A stateful one (``Trails``) also reads
what it made on earlier frames, so it runs once for every frame, changed or not, and the chain
keeps its images between runs; ``run`` is told which frame it is (``step``), and the effect's
state moves on only when that number does, so reading a frame twice does not step it twice.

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

Trails
------

A float image (``rgba32float``: a fade rounded to 8 bits, or even to 16-bit floats near white,
stalls at a faint ghost that never goes) holds the effect's last output, its history. Each
frame, the history is faded towards the background colour by ``decay`` and then, per channel,
the frame or the faded history is kept, whichever differs more from the background it was
drawn over (the history's is the one of its own frame, so a background that changes is not
trailed). The result is the effect's output and the next frame's history; ``Trails`` says
what that means for the picture.
"""

import math
import struct
from collections.abc import Iterable
from pathlib import Path

from kiln.graphics.pipeline_cache import next_owner_key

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

    On small pale dots on black, the defaults make a soft halo that is clearly there.
    ``Bloom(0.8, 8, 0.3)`` is barely visible, ``Bloom(0.6, 16, 0.8)`` reads as glowing at a
    glance, and ``Bloom(0.5, 24, 1.0)`` starts to haze the whole frame around dense groups.
    The glow is whitish rather than coloured, as it adds only the part of a colour above the
    threshold. A ``Bloom`` takes about 0.3 ms of GPU time at 1920 x 1080 (measured at radii
    6, 12 and 30), and runs again only when the frame or one of its three values changes.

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

    See also: ``Window.fx``, ``Trails``.
    """

    stateful = False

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

    @property
    def settings(self) -> tuple:
        """The values the glow depends on, to tell that one changed."""
        return (self._threshold, self._radius, self._strength)

    def __repr__(self) -> str:
        return f"Bloom(threshold={self.threshold}, radius={self.radius}, strength={self.strength})"


class Trails:
    """Motion trails: what moved leaves a fading copy of itself. Put it in ``kiln.window.fx``.

        kiln.window.fx = [kiln.Trails(0.92)]

    Each frame, the effect's last output is faded by ``decay`` towards the window's
    background colour and put under the new frame: a circle drawn in one frame and gone in
    the next is still there, at ``decay`` times its colour, the frame after, at ``decay`` squared
    the one after that, and so on until it is the background. The sketch keeps the automatic
    background on and draws only what is there now; the trails are not drawn by it.

    The rule, for each colour channel and the alpha, on the premultiplied pixels: let ``b``
    be the background (the colour the window was last cleared to, which is
    ``kiln.window.background`` or what ``kiln.clear`` set; transparent black in an Fbo), ``h``
    the effect's last output and ``f`` the new frame. What a frame drew is its difference from
    its own background, ``f - b``, and the history's is ``h`` minus the background it was drawn
    over. The history's difference is faded by ``decay``, and the result is ``b`` plus
    whichever of that and ``f - b`` is larger in that channel (``f - b`` if they are as large).
    So the background itself is never trailed: one that changes (``background(0)`` and then
    ``background(200)``) is the new colour on the frame it changes, and only what the sketch
    drew leaves a trail. A pixel the frame left as the background, with no trail on it, is
    the background exactly, for any clear the window holds, translucent ones included.

    On a black background the result is the brighter of the faded history and the frame, so
    light shapes leave light trails; on a white one it is the darker, so ink leaves trails.
    Two things follow. Nothing is ever added: light drawn additively every frame stays at the
    brightness it is drawn at, and does not pile up towards white. And a static picture stays
    as it is, since it is its own history. A trail pixel never has a colour channel above its
    alpha, or above the background's own value in it (a translucent clear is stored as it is).

    Trails read best on a black or a white background. On any other the rule is per channel
    and has no notion of "lighter" or "darker": a light shape drawn where a dark trail still
    is can be hidden by it until it fades (and a dark one by a light trail), because the trail
    differs more from the background than the new shape does, and where trails of different
    colours overlap the channels are chosen one by one, so the colour can be a mix of them
    that neither shape had.

    On a black background, ``Trails(0.8)`` leaves a short tail of about 5 frames and the
    default ``Trails(0.9)`` a clear tail of about 20. ``Trails(0.95)`` is long and starts to
    cross-hatch where shapes cross their own tails, and ``Trails(0.98)`` is a tangle.

    ``decay`` is **per frame**, not per second, so a trail fades twice as slowly in real
    time at half the frame rate and renders the same under ``render_frames`` at any speed. For
    a fade by time, set it each frame from the clock: a half-life of 0.3 seconds is
    ``trails.decay = 0.5 ** (kiln.clock.dt / 0.3)``.

    The history is a 32-bit float image, so a fade is exact to the visible 8 bits and reaches
    the background exactly (a ``decay`` as close to 1 as 0.9999 still does; an 8-bit history
    would stall at a faint ghost, as a 16-bit float one does near white). Every frame
    steps the fade once, however often it is read (``save_screen``, ``on_frame``) in it. A
    read after a frame was shown and before the next is drawn (a key handler's
    ``save_screen``, the last frame of ``render_frames``) is that frame as shown. If
    ``update`` drew something first, the read is the next frame so far (the last frame's
    pixels and what ``update`` drew, with this frame's fade); only the frame's final picture
    becomes the history. On a float Fbo, values above 1 (additive light) are kept and fade
    like any other.
    The history starts as the background and is dropped, so the next frame starts clean, when
    the effect leaves ``fx`` (and so when ``fx`` is set to ``[]``) or the window's size in
    pixels changes. It costs two float images (16 bytes a pixel each) the size of the frame
    while it is in ``fx``.

    Its place in the list matters. ``[kiln.Trails(), kiln.Bloom()]`` blooms the trailed
    frame, so the glow follows the trails but is not itself trailed; ``[kiln.Bloom(),
    kiln.Trails()]`` trails the bloomed frame, so the glow fades behind the shapes too. Either
    way the history is the Trails' own output, never what a later effect made of it. The first
    is the list to start from; the second keeps the head of each shape crisp, with its halo
    fading along the tail.

    Args:
        decay: How much of the history is kept each frame, from 0 (no trail) up to but not
            including 1 (a trail that never fades).

    Attributes:
        decay: As above.

    Raises:
        ValueError: ``decay`` is NaN, below 0, or 1 or more.

    See also: ``Window.fx``, ``Bloom``.
    """

    stateful = True

    def __init__(self, decay: float = 0.9) -> None:
        self.decay = decay

    @property
    def decay(self) -> float:
        """The part of the last output kept each frame; 0 up to, not including, 1."""
        return self._decay

    @decay.setter
    def decay(self, value: float) -> None:
        value = float(value)
        if not 0.0 <= value < 1.0:
            raise ValueError(f"Trails decay must be from 0 up to but not including 1, got {value}")
        self._decay = value

    @property
    def settings(self) -> tuple:
        """The values the trails depend on, to tell that one changed."""
        return (self._decay,)

    def __repr__(self) -> str:
        return f"Trails(decay={self.decay})"


def check_effects(value: object) -> list:
    """Returns ``value`` as a new list of effects, or raises the error ``fx = value`` shows."""
    from kiln.graphics.shader import Shader  # it imports the renderer, which imports this

    if isinstance(value, (str, bytes)) or not isinstance(value, Iterable):
        raise TypeError(f"fx takes a list of effects such as [kiln.Bloom()], got {value!r}")
    effects = list(value)
    for effect in effects:
        if not isinstance(effect, (Bloom, Trails, Shader)):
            raise TypeError(f"fx takes effects (Bloom, Trails or a Shader), got {effect!r}")
    if len({id(e) for e in effects}) != len(effects):
        raise ValueError("an effect can only appear once in an fx list")
    return effects


def _halved(size: tuple[int, int]) -> tuple[int, int]:
    return (size[0] + 1) // 2, (size[1] + 1) // 2


class FrameSlot:
    """One of a chain's images as an owner of the pipelines that shade it (``PipelineCache``)."""

    __slots__ = ("_key", "image")

    def __init__(self, image) -> None:
        self._key = next_owner_key()
        self.image = image


class PostChain:
    """The images and pipelines the effects of ``fx`` run with; see the module docstring.

    Args:
        ctx: The zengl context.
        vertex_shader: The full-screen triangle's vertex shader, source text.
        target: The image the frame is read from (the window's target, or an Fbo's drawing
            image), which the chain's own images are sized and formatted by.
        shade: ``Renderer2D.shade_frame``, which runs a Shader's pass.
        pipelines: The renderer's ``PipelineCache``, which holds the pipelines of those passes.
    """

    def __init__(self, ctx, vertex_shader: str, target, shade, pipelines) -> None:
        self.ctx = ctx
        self.target = target
        self._shade = shade
        self._cache = pipelines
        self._frame_slots: dict[str, FrameSlot] = {}  # image name -> its slot, once shaded
        self._vertex = vertex_shader
        self._images = {}  # name -> zengl image
        self._pipelines = {}  # (shader, destination name, source names) -> pipeline
        self._used_images: set[str] = set()  # those the current run touched
        self._used_pipelines: set[tuple] = set()
        # A stateful effect's images "trail<n>" (its output, and its history) outlive a run.
        self._slots: dict = {}  # effect -> n
        self._steps: dict = {}  # effect -> the step its history was last moved on at
        # effect -> the background its output (out_bg) and its history (history_bg) were made over
        self._out_bg: dict = {}
        self._history_bg: dict = {}
        self._next_slot = 0
        self.runs = 0  # how many times the effects have run

    def release(self) -> None:
        """Releases every image and pipeline; a later ``run`` makes them again."""
        for name in list(self._frame_slots):
            self._drop_slot(name)
        for pipeline in self._pipelines.values():
            self.ctx.release(pipeline)
        for image in self._images.values():
            self.ctx.release(image)
        self._pipelines.clear()
        self._images.clear()
        self._slots.clear()
        self._steps.clear()
        self._out_bg.clear()
        self._history_bg.clear()

    def forget(self, effects: list) -> None:
        """Drops the history of each stateful effect not in ``effects``.

        An effect listed again afterwards starts clean.

        Args:
            effects: The effects that stay; the rest lose their images and pipelines now.
        """
        for effect in [e for e in self._slots if not any(e is kept for kept in effects)]:
            n = self._slots.pop(effect)
            names = {f"trail{n}", f"trail{n}_prev"}
            self._steps.pop(effect, None)
            self._out_bg.pop(effect, None)
            self._history_bg.pop(effect, None)
            self._release_named(names)

    def _release_named(self, names: set[str]) -> None:
        """Releases the images called ``names`` and every pipeline that draws or reads them."""
        for key in [k for k in self._pipelines if k[1] in names or names & set(k[2])]:
            self.ctx.release(self._pipelines.pop(key))
        for name in names & self._images.keys():
            self._drop_slot(name)
            self.ctx.release(self._images.pop(name))

    def _slot(self, name: str, image) -> FrameSlot:
        slot = self._frame_slots.get(name)
        if slot is None:
            slot = self._frame_slots[name] = FrameSlot(image)
        return slot

    def _drop_slot(self, name: str) -> None:
        """Releases the shaders' pipelines that read or draw the image ``name``, before it goes."""
        slot = self._frame_slots.pop(name, None)
        if slot is not None:
            self._cache.release_owner(slot)

    def run(
        self,
        effects: list,
        states: dict,
        pixel_size: tuple[int, int],
        ratio: float,
        step: int,
        background: tuple[float, float, float, float],
    ):
        """Runs ``effects`` in order over the target's ``pixel_size`` corner.

        Args:
            effects: The ``fx`` list; not empty.
            states: The ``ShaderState`` each Shader in it runs with.
            pixel_size: The frame's size in pixels.
            ratio: Pixels per point.
            step: Which frame this is. A stateful effect moves its history on when it
                differs from the one it last ran at, so running again for the same frame
                (the frame changed, or an effect's values did) does not step it twice.
            background: The colour a stateful effect fades towards, as stored in the
                target (premultiplied where the target is).

        Returns:
            The image holding the result in its ``pixel_size`` corner.
        """
        self.runs += 1
        self._used_images.clear()
        self._used_pipelines.clear()
        source, source_name = self.target, "target"
        for effect in effects:
            if isinstance(effect, Trails):
                source_name = self._trails(
                    effect, source, source_name, pixel_size, step, background
                )
                source = self._images[source_name]
                continue
            bloom = isinstance(effect, Bloom)
            if bloom and effect.strength == 0.0:  # adds nothing
                continue
            name = "out1" if source_name == "out0" else "out0"  # never the image it reads
            out = self._image(name, self.target.size, self.target.format)
            if bloom:
                self._bloom(effect, source, source_name, out, name, pixel_size, ratio)
            else:
                slots = self._slot(source_name, source), self._slot(name, out)
                self._shade(states[effect], *slots, pixel_size, ratio)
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
            self._drop_slot(name)
            self.ctx.release(self._images.pop(name))

    def _image(self, name: str, size: tuple[int, int], fmt: str):
        self._used_images.add(name)
        image = self._images.get(name)
        if image is None:
            image = self._images[name] = self.ctx.image(size, fmt)
        return image

    def _trails(self, trails, frame, frame_name, pixel_size, step, background) -> str:
        """Runs one Trails over ``frame``; returns the name of the image holding its output."""
        n = self._slots.get(trails)
        if n is None:
            n = self._slots[trails] = self._next_slot
            self._next_slot += 1
        name = f"trail{n}"
        fresh = name not in self._images  # also after the images were released while unlisted
        size = self.target.size
        out = self._image(name, size, "rgba32float")
        history = self._image(f"{name}_prev", size, "rgba32float")
        if fresh:
            for image in (out, history):
                image.clear_value = background
                image.clear()
            self._history_bg[trails] = background
        elif self._steps.get(trails) != step:
            out.blit(history)  # the last frame's output is this frame's history
            self._history_bg[trails] = self._out_bg[trails]  # drawn over the background it had
        self._out_bg[trails] = background
        self._steps[trails] = step
        self._pass(
            "post_trails",
            name,
            out,
            pixel_size,
            {
                "kiln_frame": (frame_name, frame, False),
                "kiln_history": (f"{name}_prev", history, False),
            },
            kiln_decay=trails.decay,
            kiln_background=tuple(float(c) for c in background),
            kiln_history_background=tuple(float(c) for c in self._history_bg[trails]),
            kiln_float_target=float("float" in self.target.format),
        )
        return name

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


__all__ = ["Bloom", "PostChain", "Trails", "check_effects"]
