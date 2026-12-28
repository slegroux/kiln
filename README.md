<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/slegroux/kiln/main/docs/assets/logo/kiln-logo-dark.svg">
    <img alt="Kiln" src="https://raw.githubusercontent.com/slegroux/kiln/main/docs/assets/logo/kiln-logo-light.svg" height="96">
  </picture>
</p>

<p align="center">
  <img alt="Python 3.11+" src="https://img.shields.io/badge/Python-3.11%2B-3776AB">
  <img alt="macOS, OpenGL 4.1" src="https://img.shields.io/badge/macOS-OpenGL%204.1-1F1F22">
  <img alt="Licence: PolyForm Noncommercial 1.0.0" src="https://img.shields.io/badge/licence-PolyForm%20Noncommercial-1F1F22">
  <a href="https://slegroux.github.io/sisyphe/"><img alt="Made by Sisyphe" src="https://img.shields.io/badge/made%20by-Sisyphe-D9432B"></a>
</p>

<p align="center">
  <a href="https://slegroux.github.io/kiln/">Docs</a> ·
  <a href="https://slegroux.github.io/kiln/getting-started.html">Getting started</a> ·
  <a href="https://slegroux.github.io/kiln/tutorials/index.html">Tutorials</a> ·
  <a href="https://slegroux.github.io/kiln/gallery.html">Gallery</a> ·
  <a href="https://github.com/slegroux/kiln/tree/main/examples/">Examples</a> ·
  Coming from <a href="https://slegroux.github.io/kiln/p5js-to-kiln.html">p5.js</a> or <a href="https://slegroux.github.io/kiln/of-to-kiln.html">openFrameworks</a>
</p>

<p align="center"><em>Shape ideas in code. Fire them into art.</em></p>

**Sketch with agents. Sketch agents.**

Kiln is a creative-coding framework for Python on macOS. You subclass `kiln.App`, fill in
`setup`, `update` and `draw`, and call functions like `kiln.fill` and `kiln.circle`; live
state reads like data (`kiln.mouse.x`), scopes are `with` blocks, and each concept has one
name ([conventions](https://slegroux.github.io/kiln/naming.html)). It draws in 2D, and in 3D through a camera (lit boxes, spheres, meshes and thousands of
shapes in one call, with one light and no shadows), and puts the GPU in reach: pictures,
video and the camera, offscreen buffers, shaders, meshes and instancing, text, GUI panels,
sound and MIDI, and agents.

**Sketch with agents.** A coding agent can write a Kiln sketch, run it, look at what it drew
and fix it, without you in the loop, because a sketch renders to an array.
`kiln.testing.render_frames` runs any `App` in a hidden window, with scripted mouse and
keyboard input, and returns the last frame as numpy pixels:

```python
import kiln
from kiln.testing import MouseMove, render_frames


class Follow(kiln.App):
    def draw(self):
        kiln.background(18, 16, 28)
        kiln.fill(255, 122, 69)
        kiln.circle(kiln.mouse.x, kiln.mouse.y, 40)


frame = render_frames(Follow(), frames=30, size=(400, 300), events=[(10, MouseMove(200, 150))])
frame.shape, frame[150, 200]  # (300, 400, 4), and the disc's orange under the mouse
```

Arrays go in too: the bulk draw calls take numpy arrays and an image's pixels are an array
you edit in place. Every docs cell is executed, so the examples an agent learns from are
known to run. In a notebook, `kiln.show`, `kiln.sweep` and `kiln.launch` turn a sketch into
stills, contact sheets and a live window ([Design in Dandelion](https://slegroux.github.io/kiln/tutorials/dandelion.html)).

Point your agent at [llms.txt](https://slegroux.github.io/kiln/llms.txt): one page with the shape of
a sketch, how to render and look at it, and the mistakes to avoid.

**Sketch agents.** `kiln.agents` puts agents inside the sketch. You write one agent as a
class, its fields and a `step` in plain Python, in a `.py` file or a notebook cell (Kiln
compiles the step from its source), and Kiln runs every agent's step compiled, over arrays, with senses, steering forces and behaviour trees whose leaves are written for
one agent too:

```python
import numpy as np
import kiln
from kiln import agents


class Dot(agents.Agent):
    energy: float = 1.0  # a field: its type, and the value every dot starts with

    def step(self, dt):
        self.energy -= 0.1 * dt  # living costs energy
        self.pos[1] += 20 * dt  # and the dot sinks


class Sketch(kiln.App):
    def setup(self):
        rng = np.random.default_rng(3)
        self.pop = Dot.population(2000, pos=rng.uniform(0, 600, (2000, 2)))

    def draw(self):
        kiln.background(18, 18, 23)
        Dot.run(self.pop, kiln.clock.dt)  # every dot's step, compiled
        kiln.circles(self.pop.pos, 3, (92, 200, 214))


kiln.run(Sketch(), 600, 400)
```

The [agents tutorial](https://slegroux.github.io/kiln/tutorials/agents.html) builds a flock that runs from the mouse,
[ecosystems](https://slegroux.github.io/kiln/tutorials/ecosystems.html) lets agents eat, breed and evolve small brains,
and [agent minds](https://slegroux.github.io/kiln/tutorials/agent-minds.html) lets a model set goals for a few of them.
It is fast because a drawing call appends a record to a batch and the frame is drawn in a
handful of GPU calls ([performance](https://slegroux.github.io/kiln/tutorials/performance.html)).

## Install

Kiln needs macOS on Apple Silicon, Python 3.11 or newer and OpenGL 4.1:

```bash
uv add "kiln-gl @ git+https://github.com/slegroux/kiln"            # or: pip install "kiln-gl @ git+https://github.com/slegroux/kiln"
uv add "kiln-gl[sound] @ git+https://github.com/slegroux/kiln"     # with sound
```

This installs the latest `main`, which this README and the docs describe. To stay on one version, add
its tag: `...slegroux/kiln@v0.3.1`; the [releases](https://github.com/slegroux/kiln/releases) say what
each one changed. `pip install kiln-gl` from PyPI gives 0.2.0 for now, an earlier version with an
older API.

The extras are `sound`, `minds`, `video`, `midi` and `notebook`;
[Getting started](https://slegroux.github.io/kiln/getting-started.html) has the table of what each brings and which
tutorial needs it. To work from source, clone the repository and run `uv sync`.

## Status

Kiln is 0.x: a minor version may break the API, and every break is listed in the
[changelog](https://github.com/slegroux/kiln/blob/main/CHANGELOG.md), which also maps every 0.1 name to its 0.2 name.

- **Stable for 0.x:** the `App` lifecycle and `run()`, shapes, `Style` and transforms,
  `Color`, `Image`, `Texture`, `Fbo`, `Mesh`, `Font` and the math helpers.
- **Experimental (may change in any release):** `kiln.agents`, including `Minds`;
  `kiln.sound` (`Synth` and the classic synths, drums, effects, `Sequencer`, `SynthPanel`);
  `kiln.midi` (`MidiInput`, `MidiOutput`, `MidiClock`); `Video`, `Webcam` and `Motion`;
  `images` and `cutout`; the notebook helpers `show`, `sweep`, `listen` and `launch`; the `Shader` material API
  (`shade(Material)`, raw GLSL, custom `Vbo` attributes and instancing); `kiln.testing`;
  the more advanced `Gui` widgets and the presets JSON format.

The public API is `kiln` and the namespaces `kiln.agents`, `kiln.sound`, `kiln.midi`,
`kiln.testing` and `kiln.typing`; modules such as `kiln._window` and
`kiln.graphics.renderer` are internals and may change without notice.

## A first sketch

Hand the `Follow` class above to `kiln.run(Follow(), 800, 600)`: a window opens, a disc
follows the mouse, and ESC closes it. [Getting started](https://slegroux.github.io/kiln/getting-started.html) walks
through the lifecycle, colour, draw order and a first sound; the
[tutorials](https://slegroux.github.io/kiln/tutorials/index.html) take it from there, one idea per page. Run an example
with `uv run python examples/showcase.py` (`--frames 120` runs 120 frames and exits); the
[gallery](https://slegroux.github.io/kiln/gallery.html) shows each of them running.

The docs are at <https://slegroux.github.io/kiln/>. They are a Quarto site in `docs/`: build
and serve them locally with `uv sync --group docs && scripts/docs_publish.sh --render`, then
open <http://localhost:4040>; [docs/README.md](https://github.com/slegroux/kiln/blob/main/docs/README.md) has the details.
[CONTRIBUTING.md](https://github.com/slegroux/kiln/blob/main/CONTRIBUTING.md) covers the tests, the local CI gate and the benchmarks.

## Licence

Kiln is licensed under the [PolyForm Noncommercial License 1.0.0](https://github.com/slegroux/kiln/blob/main/LICENSE).

- **Free** for noncommercial use: personal study, hobby projects, private entertainment,
  research and experiments, and any use by schools, universities, charities, public research
  organisations and governments.
- **Commercial use needs a commercial licence** from [Sisyphe](https://slegroux.github.io/sisyphe/):
  companies, paid client work, commissions, performances and artworks made for sale.
- The licence covers the software, not what you make with it: work you make under it is
  yours. Kiln 0.2.0 and earlier were released under the Apache License 2.0, and copies of
  those versions stay under it.

[NOTICE](https://github.com/slegroux/kiln/blob/main/NOTICE) lists third-party material: the ported examples stay MIT
([examples/NOTICE](https://github.com/slegroux/kiln/blob/main/examples/NOTICE)), the Inter font is under the SIL Open Font License 1.1,
the bitmap font and the sample image are public domain. The Kiln name and logo, and the
[Sisyphe](https://slegroux.github.io/sisyphe/) name and logo, are trademarks of Sisyphe LLC
and are not covered by the code licence. Kiln is built by Sisyphe.
