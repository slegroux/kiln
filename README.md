<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/logo/kiln-logo-dark.svg">
    <img alt="Kiln" src="docs/assets/logo/kiln-logo-light.svg" height="96">
  </picture>
</p>

<p align="center">
  <a href="https://github.com/slegroux/kiln/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/slegroux/kiln/actions/workflows/ci.yml/badge.svg?branch=main"></a>
  <img alt="Python 3.11+" src="https://img.shields.io/badge/Python-3.11%2B-3776AB">
  <img alt="macOS, OpenGL 4.1" src="https://img.shields.io/badge/macOS-OpenGL%204.1-1F1F22">
  <a href="docs/"><img alt="Docs: Quarto" src="https://img.shields.io/badge/docs-Quarto-1F1F22"></a>
  <img alt="Licence: Apache-2.0" src="https://img.shields.io/badge/licence-Apache--2.0-1F1F22">
  <a href="https://slegroux.github.io/sisyphe/"><img alt="Made by Sisyphe" src="https://img.shields.io/badge/made%20by-Sisyphe-D9432B"></a>
</p>

<p align="center">
  <a href="docs/getting-started.qmd">Getting started</a> ·
  <a href="docs/tutorials/">Tutorials</a> ·
  <a href="docs/gallery.qmd">Gallery</a> ·
  <a href="docs/of-to-kiln.qmd">Coming from openFrameworks</a> ·
  <a href="examples/">Examples</a>
</p>

<p align="center"><em>Shape ideas in code. Fire them into art.</em></p>

Kiln is a fast creative-coding framework for Python. You subclass `kiln.App`, fill in
`setup`, `update` and `draw`, and call functions like `draw_circle` and `set_color`. If
you know [openFrameworks](https://openframeworks.cc), you already know the API, renamed to
Python style: `ofDrawCircle` is `kiln.draw_circle`, `ofBaseApp::keyPressed`
is `App.key_pressed`, and `OF_BLENDMODE_ADD` is `kiln.BlendMode.ADD`. This is the 2D core
for macOS on Apple Silicon: shapes, custom paths, transforms, blending, bitmap text,
mouse and keyboard, noise and colour. TrueType fonts, images, framebuffers, shaders,
meshes and 3D come later.

**Why it's fast.** A `draw_*` call never talks to the GPU. It does a little arithmetic in
plain Python (it applies the current transform) and appends one record to a batch. At the
end of the frame the whole batch is uploaded once and drawn in a handful of GPU calls, with
each circle, rectangle, line or glyph evaluated as a signed distance field in the fragment
shader, so there is no tessellation and edges are anti-aliased for free. For thousands
of identical-style shapes, the bulk functions (`draw_circles`, `draw_rectangles`,
`draw_lines`, `draw_ellipses`) take numpy arrays and build the records in one go.
The GL layer is [zengl](https://github.com/szabolcsdombi/zengl) with
[glfw](https://pypi.org/project/glfw/).

## Install

The repository is private for now, so you need access to it. Then, with
[uv](https://docs.astral.sh/uv/):

```bash
uv add "kiln-gl @ git+https://github.com/slegroux/kiln"
```

Kiln needs Python 3.11 or newer on macOS (Apple Silicon). It is not on PyPI yet.

## A first sketch

```python
import kiln

class Sketch(kiln.App):
    def setup(self):
        kiln.background(18, 16, 28)

    def draw(self):
        kiln.background(18, 16, 28)
        for i in range(12):
            kiln.set_color(255, 140 + i * 8, 60, 200)
            kiln.draw_circle(self.mouse_x + i * 20, self.mouse_y, 12 + i * 3)

kiln.run(Sketch(), 800, 600)
```

A window opens and a row of circles follows the mouse. ESC closes it.

## Documentation

The docs site is not published yet. Build it locally (this needs the `docs` dependency
group and [Quarto](https://quarto.org) 1.6 or newer):

```bash
uv sync --group docs
cd docs && uv run quartodoc build && uv run quarto render
```

then open `docs/_site/index.html`. It has:

- **Getting started**: the sketch lifecycle and `run()`.
- **Tutorials**: shapes, colour, transforms, noise and randomness, interaction, text,
  blending and trails, custom shapes, and performance. Every code cell is executed and
  its render shown.
- **Gallery**: the example ports below, rendered.
- **Coming from oF**: every implemented oF name and its Kiln name, and every place Kiln
  behaves differently. `uv run python scripts/check_api_map.py` keeps it in step with the code.
- **Reference**: the API, generated from the docstrings.

**Public API.** Everything you need is in `kiln` (`kiln.draw_circle`, `kiln.App`, ...)
and in `kiln.testing` for offscreen renders in tests. Those two namespaces are the public
API. Modules such as `kiln.window`, `kiln.graphics.renderer` or `kiln.graphics.tessellate`
are internals and may change without notice.

## Examples

Four sketches ported from the openFrameworks examples live in `examples/`:

```bash
uv run python examples/01_graphics.py
uv run python examples/02_polygon.py
uv run python examples/03_blending.py
uv run python examples/04_noise_field.py
```

Add `--frames 120` to any of them to run 120 frames and exit.

## Performance

`bench/bench_2d.py` times the frame in a visible 800x600 window with vsync off (no pixel
readback). Run it with `uv run python bench/bench_2d.py --check`. The numbers below are
median frame times on the Apple M3 Pro development machine, 2026-10-09, after 20 warm-up
frames and over 120 timed frames, from the better of two runs at load average 2.4 on 12
cores (lightly loaded; a quiet machine should do slightly better).

| Scenario | Frame, median |
|---|---:|
| 10,000 `draw_circle` calls | 6.8 ms |
| 10,000 `draw_rectangle` calls | 7.3 ms |
| 1,000 five-vertex `begin_shape` polygons | 12.3 ms |
| 2,000 bitmap glyphs | 1.7 ms |
| 10,000 `draw_circles` (bulk) | 0.38 ms |
| 100,000 `draw_circles` (bulk) | 2.0 ms |
| 200,000 `draw_circles` (bulk) | 7.0 ms |
| 500 alternating SDF / custom-shape segments | 3.6 ms |

The project goal is 10,000 immediate-mode shapes within 16.7 ms (60 fps), and 200,000
bulk circles within the same budget; both pass (`--check` exits 0). Immediate calls cost
about 0.65 µs each in Python; bulk calls about 10-15 ns per shape.

## Tests

```bash
uv sync
uv run pytest -q
```

Tests open hidden (and a few visible) windows. They run as a background app, so they never
take focus from your terminal or editor. To run examples or the benchmark the same way,
set `KILN_BACKGROUND=1`:

```bash
KILN_BACKGROUND=1 uv run python examples/01_graphics.py --frames 120
KILN_BACKGROUND=1 uv run python bench/bench_2d.py --check
```

The pixel tests open a hidden OpenGL window, so they need a macOS GUI session.

## Licence

Kiln is licensed under the [Apache License 2.0](LICENSE); see [NOTICE](NOTICE) for
third-party material (the examples ported from openFrameworks stay MIT, and the bundled
font and images are public domain).

The Kiln name and logo, and the [Sisyphe](https://slegroux.github.io/sisyphe/) name and
logo, are trademarks of Sisyphe LLC and are not covered by the code licence.

## Built by [Sisyphe](https://slegroux.github.io/sisyphe/)

Kiln is built by [Sisyphe](https://slegroux.github.io/sisyphe/).
