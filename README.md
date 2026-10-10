# Kiln

Kiln is a creative-coding framework for Python, in the spirit of
[openFrameworks](https://openframeworks.cc). You subclass `kiln.App`, fill in `setup`,
`update` and `draw`, and call functions like `draw_circle` and `set_color`. The names
follow oF, in Python style: `ofDrawCircle` is `kiln.draw_circle`, `ofBaseApp::keyPressed`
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
uv add git+https://github.com/slegroux/kiln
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
readback). Run it with `uv run python bench/bench_2d.py`. The numbers below are median
frame times from one sanity run on the Apple M3 Pro development machine, with other
work running (load average 3.1 on 12 cores), after 20 warm-up frames and over 120 timed
frames. They are not a quiet-machine measurement, and re-measuring after the latest
tessellation changes is still open.

| Scenario | Frame, median |
|---|---:|
| 10,000 `draw_circle` calls | 13.1 ms |
| 10,000 `draw_circles` (bulk) | 1.95 ms |
| 100,000 `draw_circles` (bulk) | 10.3 ms |
| 200,000 `draw_circles` (bulk) | 21.0 ms |

The project goal is 10,000 immediate-mode shapes in 16.7 ms (60 fps). That sanity run met
it, and it did not meet the same budget for 200,000 bulk circles; the frame is mostly the
time spent building records in Python and numpy.

## Tests

```bash
uv sync
uv run pytest -q
```

The pixel tests open a hidden OpenGL window, so they need a macOS GUI session.

## Built by Sisyphe

Kiln is built by Sisyphe.

## Licence

No licence has been chosen yet.
