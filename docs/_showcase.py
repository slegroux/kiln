"""The showcase's panels and the tutorials that teach them: one table for the whole site.

The gallery's panel table and the header of each tutorial with a panel are both printed
from ``PANELS``, in hidden cells with ``output: asis``:

    from _showcase import gallery_table, header
    gallery_table()        # in gallery.qmd
    header("shapes")       # at the top of tutorials/shapes.qmd

``scripts/render_showcase.py`` crops each panel a tutorial uses out of the showcase
picture, as ``docs/media/showcase-NN.jpg``. A page's cells run again only when its
``.qmd`` changes, so after editing this table delete ``docs/_freeze/<page>`` for the
pages it touches; ``tests/test_docs_showcase.py`` fails until their frozen output agrees.
"""

import sys
from pathlib import Path
from typing import NamedTuple


class Panel(NamedTuple):
    shows: str  # what the panel shows, in the gallery's table and the tutorials' headers
    tutorials: list[tuple[str, str]]  # the tutorials that teach it, as (title, page)
    verb: str = "hover"  # how to try it live: "<verb> panel NN"


# The Showcase method that draws a panel -> what it shows, the tutorials that teach it (pages
# under docs/tutorials/), and how to try it. The panel numbers follow the showcase's own order.
PANELS = {
    "p_primitives": Panel(
        "circles, ellipses, rectangles, triangles, fill, stroke and lines; "
        "`RectMode.CORNER` and `CENTER`",
        [("Shapes", "shapes")],
    ),
    "p_color": Panel("`fill`, `stroke` and `tint`, HSB, hex, named colours", [("Color", "color")]),
    "p_blend": Panel(
        "the six `Blend` modes over a two-tone ground", [("Blending and trails", "blending")]
    ),
    "p_transforms": Panel(
        "`with transform()`, rotate, scale, shear, a fractal tree", [("Transforms", "transforms")]
    ),
    "p_style": Panel(
        "`with style()` and `style()` (click it)", [("Transforms", "transforms")], "click"
    ),
    "p_winding": Panel(
        "polygon winding rules, holes, union, open and closed paths",
        [("Custom shapes", "custom-shapes")],
    ),
    "p_curves": Panel(
        "Catmull-Rom curves and beziers, curve resolution", [("Custom shapes", "custom-shapes")]
    ),
    "p_bulk": Panel(
        "`circles` and friends: hundreds of shapes in four calls",
        [("Performance", "performance")],
    ),
    "p_noise": Panel(
        "`noise`, `signed_noise`, seeds, gaussians",
        [("Noise and randomness", "noise-and-randomness")],
    ),
    "p_math": Panel(
        "`map`, `clamp`, `lerp`, `wrap`, `normalize` and more",
        [("Noise and randomness", "noise-and-randomness")],
    ),
    "p_input": Panel(
        "mouse, keys, modifiers, scroll, file drops, window events",
        [("Interaction", "interaction")],
    ),
    "p_images": Panel(
        "`Image`, `draw(source=)`, texture filters and wrap modes",
        [
            ("Images", "images"),
            ("Pixels and screen", "pixels"),
            ("Video and webcam", "video"),
            ("Fired bodies", "fired-bodies"),
        ],
    ),
    "p_fbo": Panel("a float Fbo with feedback trails", [("Offscreen drawing", "offscreen")]),
    "p_shader": Panel(
        "one `Shader`, every pixel; a bad source raises `ShaderError`",
        [("Shaders", "shaders"), ("Raw shaders", "raw-shaders")],
    ),
    "p_mesh": Panel("`PrimitiveMode`s, static and streamed `Vbo`s", [("Meshes", "meshes")]),
    "p_text": Panel(
        "`Font`: the three Inter weights, an ink box, baseline and metrics, "
        "a wrapped paragraph, text on a wave",
        [("Text", "text")],
    ),
    "p_gui": Panel(
        "a `kiln.Gui` of its own, always shown: sliders, a choice and a button tune a rose",
        [("GUI", "gui")],
        "use the controls in",
    ),
    "p_instancing": Panel(
        "2,048 arrows in one instanced draw, each with its own colour and orbit "
        "(`Vbo.upload_attribute`, `draw(instances=)`); hover to turn them to the mouse",
        [("Instancing", "instancing")],
    ),
    "p_gpgpu": Panel(
        "8,192 particles stepped on the GPU: ping-pong `RGBA32F` Fbos, a step material and "
        "a raw `Shader` that draws them from the position texture (hover to stir)",
        [("GPGPU particles", "gpgpu"), ("Ripples from the camera", "ripple-pool")],
    ),
    "p_agents": Panel(
        "`kiln.agents`: a flock of about 200 and a predator written as one `Agent` class, "
        "steered by separate, align, cohere, evade and pursue; the prey graze a moss `Field`, "
        "pay for living (`metabolize`), breed (`reproduce`) and `die`, and each one's "
        "behaviour tree decides (hover to see it)",
        [
            ("Agents: a flock that decides", "agents"),
            ("Flows and currents", "flows-and-currents"),
            ("Ecosystems: fields, life and evolved brains", "ecosystems"),
            ("Multimodal agents: one body, seen and heard", "multimodal-agents"),
            ("Agent minds: a model that sets goals", "agent-minds"),
        ],
    ),
    "p_sound": Panel(
        "silent until clicked: a `Synth` note (x sets the pitch), a `Pluck`, and a bar of "
        "`Kick`, `Snare` and `HiHat` in a `Sequencer` with its playhead and a `Reverb` on "
        "the master, with `master.spectrum()` and `master.level()` drawn live; "
        "needs `kiln-gl[sound]`",
        [
            ("Sound", "sound"),
            ("Synth", "synth"),
            ("Classic synths", "classic-synths"),
            ("Synth panel", "synth-panel"),
            ("Sound controls", "sound-controls"),
            ("Plucks and sound effects", "sfx"),
            ("Drums", "drums"),
            ("Sequencer", "sequencer"),
            ("Effects", "effects"),
            ("Audio-reactive", "audio-reactive"),
            ("MIDI", "midi"),
            ("Making a track", "melodic-techno"),
        ],
        "click",
    ),
}

RUN = "uv run python examples/showcase.py"


def _showcase():
    """examples/showcase.py, whose panel order gives every panel its number."""
    examples = Path(__file__).resolve().parent.parent / "examples"
    if str(examples) not in sys.path:
        sys.path.insert(0, str(examples))
    import showcase

    return showcase


def number(name: str) -> int:
    """The panel's number in the showcase (from 1), for the Showcase method ``name``."""
    return _showcase().slot(name) + 1


def crop_name(panel: int) -> str:
    """The file a panel's crop is saved as, under docs/media/."""
    return f"showcase-{panel:02d}.jpg"


def panels_for(page: str) -> list[str]:
    """The panels (Showcase method names) whose tutorials include ``page``, in showcase order."""
    names = [name for name, panel in PANELS.items() if page in (p for _, p in panel.tutorials)]
    return sorted(names, key=number)


def used_panels() -> list[str]:
    """The panels at least one tutorial shows, so the only ones worth a crop."""
    return sorted((name for name, panel in PANELS.items() if panel.tutorials), key=number)


def try_it(names: list[str]) -> str:
    """How to try these panels live: "hover panel 05 and click panel 06"."""
    groups: list[tuple[str, list[int]]] = []  # neighbours with the same verb share it
    for name in names:
        verb = PANELS[name].verb
        if groups and groups[-1][0] == verb:
            groups[-1][1].append(number(name))
        else:
            groups.append((verb, [number(name)]))
    return " and ".join(
        f"{verb} panel{'s' if len(ns) > 1 else ''} {' and '.join(f'{n:02d}' for n in ns)}"
        for verb, ns in groups
    )


def gallery_table() -> None:
    """Prints the gallery's panel table: number and title, what it shows, where to learn more."""
    showcase = _showcase()
    rows = ["| Panel | Shows | Learn more |", "|---|---|---|"]
    for n, (title, name) in enumerate(showcase.PANELS, 1):
        shows, tutorials, _ = PANELS[name]
        title = title.replace("&", "and")
        learn = ", ".join(f"[{tutorial}](tutorials/{page}.qmd)" for tutorial, page in tutorials)
        rows.append(f"| {n:02d} {title} | {shows} | {learn or '—'} |")
    print("\n".join(rows))


def header(page: str) -> None:
    """Prints the top of a tutorial: its showcase panels, what they show, how to try them."""
    names = panels_for(page)
    images = "\n\n".join(
        f'![](../media/{crop_name(number(name))}){{fig-alt="Showcase panel {number(name):02d}: '
        f'{PANELS[name].shows.replace("`", "")}."}}'
        for name in names
    )
    lines = "\\\n".join(
        f"**Showcase panel {number(name):02d}:** {PANELS[name].shows}." for name in names
    )
    print(
        f"::: {{layout-ncol={len(names)}}}\n{images}\n:::\n\n{lines}\\\n"
        f"Try it live: run `{RUN}`, then {try_it(names)}, "
        f"or see [the showcase](../gallery.qmd#showcase)."
    )
