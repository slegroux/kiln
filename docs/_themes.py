# ruff: noqa: E501
"""The tutorials' themes: one table for the Tutorials menu and the tutorials index.

``THEMES`` maps each theme to its tutorials, in the order they read best as a learning path;
the order of the themes is the order of the menu and of the index. To add a tutorial, put it
in a theme; to add a theme, add one entry.

* ``tutorials/index.qmd`` prints its lists from here, in a hidden cell with ``output: asis``:

      from _themes import index_lists
      index_lists()

* ``getting-started.qmd`` prints its "What's next" the same way, from ``whats_next()``:
  a line per theme, with its blurb and its first pages.

* The Tutorials menu in ``_quarto.yml`` sits between ``# BEGIN tutorials menu`` and
  ``# END tutorials menu``. After editing ``THEMES`` run ``python docs/_themes.py`` to
  rewrite it; ``tests/test_docs_themes.py`` fails while the menu, the index or the files in
  ``docs/tutorials/`` disagree with this table.

Changing ``_quarto.yml`` or ``index.qmd`` re-renders the whole site; ``index.qmd`` is frozen,
so delete ``docs/_freeze/tutorials/index`` too when only this table changed.
"""

import json
import re
from pathlib import Path
from typing import NamedTuple

BEGIN = "          # BEGIN tutorials menu"
END = "          # END tutorials menu"
QUARTO = Path(__file__).resolve().parent / "_quarto.yml"


class Tutorial(NamedTuple):
    page: str  # the file under docs/tutorials/, without .qmd
    label: str  # its entry in the menu
    blurb: str  # what you'll learn, in the index


# fmt: off  (the blurbs are long lines)
THEMES = {
    "Drawing": [
        Tutorial(
            "shapes",
            "Shapes",
            "Circles, ellipses, rectangles, rounded corners, lines and triangles; fill, outline, and fill and stroke in two colours.",
        ),
        Tutorial(
            "color",
            "Color",
            "`kiln.Color`, HSB, hex, named colours, gradients, and a stroke colour of its own.",
        ),
        Tutorial(
            "transforms",
            "Transforms",
            "Translate, rotate and scale; `with transform()` and `with style()`; orbits and fractal trees.",
        ),
        Tutorial(
            "custom-shapes",
            "Custom shapes",
            "Polygons, stars, holes, curves and beziers with `with shape()`.",
        ),
        Tutorial(
            "noise-and-randomness",
            "Noise and randomness",
            "Random scatter, simplex noise fields and animated flow.",
        ),
        Tutorial(
            "blending",
            "Blending and trails",
            "Additive light, multiply, screen, and fading trails with `window.auto_clear = False`.",
        ),
        Tutorial(
            "text",
            "Text",
            "The pixel font (labels, highlights, an FPS counter, text on a circle), then TrueType: the bundled Inter weights, measuring and centring, line height, turned text and a type ring.",
        ),
    ],
    "Pictures and video": [
        Tutorial(
            "images",
            "Images",
            "Load pictures and draw them scaled, tinted, see-through and as sprites.",
        ),
        Tutorial(
            "pixels",
            "Pixels and screen",
            "Edit pixels, filter and tile textures, shrink with mipmaps, grab the screen.",
        ),
        Tutorial(
            "offscreen",
            "Offscreen drawing",
            "Draw into an `Fbo` and reuse it: posters, feedback trails, float glow and ping-pong simulations.",
        ),
        Tutorial(
            "video",
            "Video and webcam",
            "Play a movie file and draw the live camera like a picture: playback controls, shaders and Fbos, and the frame as a numpy array.",
        ),
    ],
    "3D": [
        Tutorial(
            "3d",
            "3D",
            "A `kiln.Camera` and `with cam:`: lit boxes, spheres, planes and cylinders; textures, your own meshes, thousands of shapes in one call, 3D lines, orbiting with the mouse, labels at 3D points, and layering with 2D.",
        ),
        Tutorial(
            "realistic",
            "Realistic light and models",
            "Make 3D shapes look like things in a room: `kiln.environment`, metal and roughness, soft shadows, models from glTF files, and a physics engine to move them.",
        ),
    ],
    "GPU": [
        Tutorial(
            "shaders",
            "Shaders",
            "Colour anything with your own GLSL material: gradients, patterns, duotones.",
        ),
        Tutorial(
            "raw-shaders",
            "Raw shaders",
            "Write the whole vertex and fragment program: a triangle, a relief lit from its normals, a model loaded from a file.",
        ),
        Tutorial(
            "meshes",
            "Meshes",
            "Vertices, colours and primitive modes; textured, warped images; generative ribbons and wireframes.",
        ),
        Tutorial(
            "instancing",
            "Instancing",
            "One shape drawn thousands of times in one call, each copy with its own data: a swarm of 4,096 fish.",
        ),
        Tutorial(
            "gpgpu",
            "GPGPU particles",
            "A quarter of a million particles simulated on the GPU with ping-pong float Fbos.",
        ),
        Tutorial(
            "ripple-pool",
            "Ripples from the camera",
            "A worked example: a pool of water your movement ripples, with the wave equation in a float Fbo, refraction and caustics, and `kiln.Motion` turning the camera into a force.",
        ),
    ],
    "Interaction": [
        Tutorial(
            "interaction",
            "Interaction",
            "Mouse, keyboard, scrolling and dropped files, shown with scripted input.",
        ),
        Tutorial(
            "gui",
            "GUI",
            "`kiln.Gui`: sliders, toggles, buttons, colour pickers, XY pads, ranges, knobs, choices, text fields, monitors and folders that tune your sketch while it runs; presets, and how panels and your mouse code coexist.",
        ),
        Tutorial(
            "osc",
            "OSC",
            "Receive and send OSC messages, to let music software drive a sketch: a mailbox that lands before `update`, and a bounded queue for floods.",
        ),
        Tutorial(
            "live-react",
            "Live reactors",
            "Turn a track of an Ableton Live Set into movement, one line per mapping: a flash on a hit, a chase, a key per pitch, a glow that follows the loudness, a chord held while it sounds.",
        ),
    ],
    "Sound": [
        Tutorial(
            "sound",
            "Sound",
            "Play a synth from your sketch: notes, pitch, and a filter you can turn with the mouse.",
        ),
        Tutorial(
            "synth",
            "Synth",
            "Shape a sound: waveforms, two oscillators, the filter's types and resonance, envelopes, an LFO, drive and the presets.",
        ),
        Tutorial(
            "drums",
            "Drums",
            "Eight drums synthesised the way the TR-808 and TR-909 make them, no recordings: kick, snare, clap, hats, toms and more.",
        ),
        Tutorial(
            "sequencer",
            "Sequencer",
            "Patterns in steps: 16-step bars, swing, notes per step and automation, timed to the sample.",
        ),
        Tutorial(
            "effects",
            "Effects",
            "Echoes, reverb, filters and drive on an instrument or the master bus, to give a sound its place and character.",
        ),
        Tutorial(
            "audio-reactive",
            "Audio-reactive visuals",
            "Draw the sound: loudness, a spectrum of 64 bands and the waveform, live from a synth or your microphone.",
        ),
        Tutorial(
            "melodic-techno",
            "Making a track",
            "All the pieces together: synth, drums, sequencer and effects in one track, with visuals on the beat.",
        ),
        Tutorial(
            "classic-synths",
            "Classic synths",
            "Build the sound of the Minimoog, Juno-60, Prophet-5 and OB-X from oscillators, filters, sync, unison and presets.",
        ),
        Tutorial(
            "sfx",
            "Plucks and sound effects",
            "A bright plucked synth for melodies, and game-style sound effects from presets or a seed.",
        ),
        Tutorial(
            "midi",
            "MIDI",
            "Play and shape a synth from a keyboard or controller, and lead Ableton with notes and clock.",
        ),
        Tutorial(
            "synth-panel",
            "Synth panel",
            "Every control of a synth as knobs on screen, in the layout of a classic or the SFC-60's faceplate, with a MIDI controller on them.",
        ),
        Tutorial(
            "sound-controls",
            "Sound controls",
            "Put a step grid, a spectrum, a scope, a keyboard and pads on a panel, and bind a slider to a synth.",
        ),
    ],
    "Agents": [
        Tutorial(
            "agents",
            "Agents",
            "`kiln.agents`: one agent written as a class with a `step`, run for every agent; senses, steering forces and a behaviour tree of its own leaves; a flock that runs from the mouse, then hunters and prey.",
        ),
        Tutorial(
            "flows-and-currents",
            "Flows and currents",
            "Steer agents by the world: along a path and round obstacles, down a noise `FlowField`, through a current they stir and that carries their paint, and through a real `Fluid` whose eddies outlast the swimmer.",
        ),
        Tutorial(
            "ecosystems",
            "Ecosystems",
            "Food `Field`s that agents eat and that grow back; genes, `metabolize`, `reproduce` and `die`, so traits evolve under selection; `rays`, batched `Brains` and `next_generation`, so foragers' brains evolve to find food.",
        ),
        Tutorial(
            "living-patterns",
            "Living patterns",
            "Four rules from four papers, one at a time: `agents.sniff` grows a slime mould's network from its own trail, `primordial` gathers a soup of specks into colonies, `blocked` and a `Field` of permeability let termites wall the ground, and `heard` nudges agents with spike trains.",
        ),
        Tutorial(
            "biome",
            "Biome",
            "Four species in one world that meet only through fields: primordial particles make nutrient, a Physarum mould follows its trail and the food, boids hunt and breathe, termites wall the ground; spike trains nudge.",
        ),
        Tutorial(
            "modelling",
            "How Kiln models agents",
            "One object per agent, one array per field, or a class over arrays; what goes in a `step` and what is a call on the world; `Field` beside `FlowField`; direct sensing, fields and messages; and what is still outside a step.",
        ),
        Tutorial(
            "multimodal-agents",
            "Multimodal agents",
            "An agent that breathes on screen and in the speakers by one `Rhythm`; `Voices` for the most salient, then thousands heard as voices, partials and a crowd; `Messages` and calls that are heard where they are made.",
        ),
        Tutorial(
            "agent-minds",
            "Agent minds",
            "`Minds`: a few agents possessed by Claude, off the frame loop; intent fields and `intent_age`, a scripted mind first, then the real model's cost and latency; minds that speak, hear and wake on events; caps, bounded authority and what reaches the model.",
        ),
        Tutorial(
            "fired-bodies",
            "Fired bodies",
            "The capstone: `kiln.cutout` cuts the figures off a photograph of public-domain museum objects; `kiln.images` draws them many times in one call, and `bend=` makes each swim, pulse or flap; a `Rhythm` whose rate follows speed drives the bodies and `Voices` plays the same beat.",
        ),
    ],
    "Workflow": [
        Tutorial(
            "performance",
            "Performance",
            "Why Kiln is fast, the bulk numpy API for hundreds of thousands of shapes, and a stress scene that pushes it to the limit.",
        ),
        Tutorial(
            "dandelion",
            "Dandelion",
            "`kiln.show`, `kiln.sweep`, `kiln.listen` and `kiln.launch`: stills, contact sheets and sound inline in a dialog, a live window you steer from a cell, and the trace of how each picture was made.",
        ),
    ],
}
# fmt: on

# One sentence per theme, for getting started's "What's next" (whats_next): the outcome, what
# you can do once you have read it.
THEME_BLURBS = {
    "Drawing": "You can draw any 2D picture you can describe, still or moving, and give it grain with noise.",
    "Pictures and video": "You can bring in a picture, a movie or the camera, work on its pixels and draw into buffers of your own.",
    "3D": "You can draw lit 3D shapes through a camera, thousands at a time, and put 2D text and a GUI over them.",
    "GPU": "You can colour anything with your own GLSL, draw thousands of copies in one call and run a simulation on the GPU.",
    "Interaction": "You can make a sketch answer the mouse and keyboard and tune it from a panel while it runs.",
    "Sound": "You can play synths and drums from a sketch, sequence and shape them, drive them from MIDI and draw what you hear.",
    "Agents": "You can write an agent as a class and run thousands of them compiled, from a flock to bodies with a voice and minds set by a model.",
    "Workflow": "You can keep a sketch fast as it grows and design it from a notebook, with stills, contact sheets and a live window.",
}


def pages() -> list[str]:
    """Every tutorial page, in menu order."""
    return [t.page for tutorials in THEMES.values() for t in tutorials]


def menu_block() -> str:
    """The lines of the Tutorials menu's entries: Overview, then a header per theme."""
    pad = " " * 10
    lines = [f"{pad}- text: Overview", f"{pad}  href: tutorials/index.qmd"]
    for theme, tutorials in THEMES.items():
        lines += [f'{pad}- text: "---"', f"{pad}- text: {json.dumps(theme)}"]
        for t in tutorials:
            lines += [f"{pad}- text: {json.dumps(t.label)}", f"{pad}  href: tutorials/{t.page}.qmd"]
    return "\n".join(lines) + "\n"


def write_menu() -> None:
    """Rewrite the menu in _quarto.yml from THEMES."""
    text = QUARTO.read_text()
    head, rest = text.split(BEGIN + "\n")
    _, tail = rest.split(END + "\n")
    QUARTO.write_text(f"{head}{BEGIN}\n{menu_block()}{END}\n{tail}")


def index_lists() -> None:
    """Print the index's lists: a heading per theme and a table of its tutorials."""
    for theme, tutorials in THEMES.items():
        print(f"\n### {theme}\n\n| Tutorial | What you'll learn |\n|---|---|")
        for t in tutorials:
            print(f"| [{t.label}]({t.page}.qmd) | {t.blurb} |")


def whats_next(first: int = 3) -> None:
    """Print getting started's "What's next": a line per theme with its blurb and ``first`` pages.

    The links are relative to ``docs/`` (the page lives there); the theme's name links to
    its section of the tutorials index.
    """
    for theme, tutorials in THEMES.items():
        anchor = re.sub(r"[^a-z0-9]+", "-", theme.lower()).strip("-")
        links = ", ".join(f"[{t.label}](tutorials/{t.page}.qmd)" for t in tutorials[:first])
        lead = "Read" if len(tutorials) == 1 else "Start with"
        print(
            f"- **[{theme}](tutorials/index.qmd#{anchor}).** {THEME_BLURBS[theme]} {lead} {links}."
        )


if __name__ == "__main__":
    write_menu()
