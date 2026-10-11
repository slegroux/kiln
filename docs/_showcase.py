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

# Panel number (as numbered in the showcase) -> what it shows, and the tutorials that teach
# it as (title, page under docs/tutorials/).
PANELS = {
    1: (
        "circles, ellipses, rectangles, triangles, fill, stroke and lines",
        [("Shapes", "shapes")],
    ),
    2: ("`RectMode.CORNER` and `CENTER`", [("Shapes", "shapes")]),
    3: ("every `set_color` form, HSB, hex, named colours", [("Color", "color")]),
    4: ("the six `BlendMode`s over a two-tone ground", [("Blending and trails", "blending")]),
    5: ("`push_matrix`, rotate, scale, shear, a fractal tree", [("Transforms", "transforms")]),
    6: ("`push_style` and `set_style` (click it)", [("Transforms", "transforms")]),
    7: (
        "polygon winding rules, holes, union, open and closed paths",
        [("Custom shapes", "custom-shapes")],
    ),
    8: ("Catmull-Rom curves and beziers, curve resolution", [("Custom shapes", "custom-shapes")]),
    9: (
        "`draw_circles` and friends: hundreds of shapes in four calls",
        [("Performance", "performance")],
    ),
    10: (
        "`noise`, `signed_noise`, seeds, gaussians",
        [("Noise and randomness", "noise-and-randomness")],
    ),
    11: (
        "`map`, `clamp`, `lerp`, `wrap`, `normalize` and more",
        [("Noise and randomness", "noise-and-randomness")],
    ),
    12: (
        "mouse, keys, modifiers, scroll, file drops, window events",
        [("Interaction", "interaction")],
    ),
    13: (
        "`Image`, `draw_subsection`, texture filters and wrap modes",
        [("Images", "images"), ("Pixels and screen", "pixels")],
    ),
    14: ("a float Fbo with feedback trails", [("Offscreen drawing", "offscreen")]),
    15: ("one `Shader`, every pixel; a bad source raises `ShaderError`", [("Shaders", "shaders")]),
    16: ("`PrimitiveMode`s, static and streamed `Vbo`s", [("Meshes", "meshes")]),
    17: (
        "`TrueTypeFont`: the three Inter weights, an ink box, baseline and metrics, "
        "a wrapped paragraph, text on a wave",
        [("Text", "text")],
    ),
    18: (
        "a `kiln.Gui` of its own, always shown: sliders, a choice and a button tune a rose",
        [("GUI", "gui")],
    ),
}

RUN = "uv run python examples/showcase.py"


def crop_name(panel: int) -> str:
    """The file a panel's crop is saved as, under docs/media/."""
    return f"showcase-{panel:02d}.jpg"


def panels_for(page: str) -> list[int]:
    """The panels whose tutorials include ``page``, in order."""
    return [n for n, (_, tutorials) in PANELS.items() if page in (p for _, p in tutorials)]


def used_panels() -> list[int]:
    """The panels at least one tutorial shows, so the only ones worth a crop."""
    return [n for n, (_, tutorials) in PANELS.items() if tutorials]


def gallery_table() -> None:
    """Prints the gallery's panel table: number and title, what it shows, where to learn more."""
    examples = Path(__file__).resolve().parent.parent / "examples"
    if str(examples) not in sys.path:
        sys.path.insert(0, str(examples))
    import showcase

    rows = ["| Panel | Shows | Learn more |", "|---|---|---|"]
    for n, (shows, tutorials) in PANELS.items():
        title = showcase.PANELS[n - 1][0].replace("&", "and")
        learn = ", ".join(f"[{name}](tutorials/{page}.qmd)" for name, page in tutorials)
        rows.append(f"| {n:02d} {title} | {shows} | {learn or '—'} |")
    print("\n".join(rows))


def header(page: str) -> None:
    """Prints the top of a tutorial: its showcase panels, what they show, how to try them."""
    panels = panels_for(page)
    images = "\n\n".join(
        f'![](../media/{crop_name(n)}){{fig-alt="Showcase panel {n:02d}: '
        f'{PANELS[n][0].replace("`", "")}."}}'
        for n in panels
    )
    lines = "\\\n".join(f"**Showcase panel {n:02d}:** {PANELS[n][0]}." for n in panels)
    which = " and ".join(f"{n:02d}" for n in panels)
    print(
        f"::: {{.showcase-header layout-ncol=2}}\n{images}\n:::\n\n{lines}\\\n"
        f"Try it live: hover panel{'s' if len(panels) > 1 else ''} {which} in `{RUN}`, "
        f"or see [the showcase](../gallery.qmd#showcase)."
    )
