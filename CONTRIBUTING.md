# Contributing to Kiln

This page is for working on Kiln itself: the tests, the local CI gate that stands in for
GitHub Actions, the benchmarks and why the engine is built the way it is. For using Kiln,
start at the [README](README.md); for building the docs site, see
[docs/README.md](docs/README.md).

## Set up

```bash
git clone https://github.com/slegroux/kiln && cd kiln
uv sync                                   # the package and the dev group
uv sync --all-extras --group docs         # plus every extra and the docs tools
```

`uv sync` installs the `dev` group with the package: pytest (with its timeout and xdist
plugins), ruff, pyright, beartype, py-trees, pyyaml, and the two packages the docs-helper
tests use (`ipython` and `imageio-ffmpeg`). The extras (`sound`,
`minds`, `video`, `midi`, `notebook`) are optional at runtime, so a test that needs one
skips when it is missing; `--all-extras` runs them all.

## Tests

```bash
uv run pytest -q
```

Tests open hidden (and a few visible) OpenGL windows, so they need a macOS GUI session.
`tests/conftest.py` sets `KILN_BACKGROUND=1`, which makes every window a background app
that never takes focus from your terminal or editor, `KILN_CAMERA=none`, which makes
`kiln.Webcam` see no camera, and `KILN_AUDIO=offline`, which runs the sound engine with no
output device. Set the same when you run an example, a bench or a scripted
render yourself:

```bash
KILN_BACKGROUND=1 uv run python examples/01_graphics.py --frames 120
KILN_BACKGROUND=1 uv run python bench/bench_2d.py --check
```

The markers (`[tool.pytest.ini_options]` in `pyproject.toml`) select what runs:

| Marker | What it marks | How it runs |
|---|---|---|
| `gpu` | needs an OpenGL context: every test that calls `render_frames` or `kiln.run` | the GL-free selection is `-m "not gpu"` |
| `gpu_heavy` | the costly GPU tests (every-example renders, doc stills, texture churn) | `-m "gpu and not gpu_heavy"` is the smoke set |
| `slow` | long churn, leak and randomised tests | deselect while iterating with `-m "not slow"` |
| `sim` | seeded simulation runs of `kiln.agents`, 10k-20k steps each | skipped unless asked for: `uv run pytest -m sim` |
| `long` | the long form of a test that also has a short form in the other steps | left out unless named: `uv run pytest -m long`; `scripts/ci_local.sh --all` runs it |
| `agents_slow` | the slow agent-class tests (`tests/test_agents_class*.py`, set by `tests/conftest.py`) | the local CI's `agents-slow` step, when the change needs them |
| `perf` | timing-sensitive regression guards | run by default; `-m "not perf"` drops them |
| `gpu_timing` | a gpu or slow test whose result depends on wall-clock time or on having the machine to itself (frame rate, latency, pacing, minimised windows, all-core runs); every `perf` test has it (`tests/conftest.py`). Mark a new test of that kind | `scripts/ci_local.sh --timing`, alone; every other gpu or slow test runs side by side in its `gpu` step |
| `audio` | needs an audio output device | deselect with `-m "not audio"` |
| `midi` | opens real MIDI ports | `uv run --extra midi pytest -m midi` |
| `camera` | opens a real camera (`KILN_CAMERA_DEVICE`, default "EMEET PIXY") | `uv run pytest -m camera` |
| `network` | calls a real model (the `minds` extra and a login) | `uv run pytest -m network` |
| `kiln_messages` | asserts Kiln's own error messages, reached only with `KILN_TYPECHECK=0` | GitHub's unchecked jobs, and `scripts/ci_local.sh --all` |

A test that renders a frame or runs an app is marked `gpu`: without the mark it runs in
the GL-free selection and fails where there is no display. Every test has a 300 s
timeout (`timeout_method = "thread"`, so a test stuck in C code still dies): never run with
`--timeout=0` or `-p no:timeout`; give one test longer with `@pytest.mark.timeout(N)`.
The local CI's test steps print a `WARN  slow test:` line for each unmarked test over a
second, unless `tests/over_one_second.py` allows it (`KILN_SLOW_REPORT=1` turns it on for a
plain pytest run). It is only a warning.

## Before a merge: local CI

GitHub's runners have no OpenGL 4.1 context, so the workflows there run only the tests that
need no window, and `scripts/ci_local.sh` is the merge gate. It checks the exact commit in a
clean checkout and installs every environment from `uv.lock`, so nothing uncommitted and no
stale lock can make it pass.

```bash
scripts/ci_local.sh            # the gate, on HEAD (or name another commit)
scripts/ci_local.sh --plan     # what it would run, without running it
scripts/ci_local.sh --post     # and record the result as `local-ci` on GitHub
scripts/ci_local.sh --fresh    # run again what already passed on this commit
scripts/ci_local.sh --timing   # only the speed checks, on a quiet Mac
scripts/ci_local.sh --all      # every test, whatever changed
```

**Always run:** ruff, pyright, the API map, the build, every windowless test on Python 3.13,
the import and collection of every test on 3.11 (GitHub runs them there and on 3.14), and the
docs: the API reference, every page rendered from its frozen output, the gallery tests. A page
whose `.qmd` changed without a re-render fails.

**Run when the change needs them:** the window, audio and slow agent-class tests, by the folder
of each changed file (against `origin/main`).

| Changed | Also runs |
| --- | --- |
| `src/kiln/graphics`, `src/kiln/gui` | every window test |
| `src/kiln/sound` | every window and audio test |
| anything else in `src/kiln`, the test helpers, `pyproject.toml`, `uv.lock`, the script itself, or a path not named here | every window, audio and slow agent-class test |
| a test file | that file |
| `docs`, `examples` | the test files that read them |
| prose, `.github`, the docs scripts | nothing more |

`select_tests` in the script is this table.

**A clean Mac.** `gh workflow run macos.yml` runs the windowless and the slow agent-class tests on
one of GitHub's, before a release say. It is started by hand because GitHub often has none free,
and a run that waits in vain counts as failed.

**Speed checks are separate.** The `perf` and `gpu_timing` tests measure wall-clock time, so a
busy Mac fails them with nothing wrong. Run `--timing` before a release and after a change that
could make Kiln slower. A test that measures time must carry `gpu_timing`: unmarked, it would
share the machine with two other windows and fail only in the gate.

The first failing step stops the others and is named with its log (under
`~/.cache/kiln-ci/<sha>`). A pass ends with `LOCAL CI PASSED <sha> in <N> s (<what ran>)`. A
step that passed on a commit is not run again on it.

## Benchmarks

`bench/bench_2d.py` times the frame in a visible 800x600 window with vsync off (no pixel
readback). Run it with `KILN_BACKGROUND=1 uv run python bench/bench_2d.py --check`. The
numbers below are median frame times on the Apple M3 Pro development machine, from one run
on 2026-10-10, after 20 warm-up frames and over 120 timed frames, at load average 3.7 on 12
cores (other jobs were running, so the bench flagged them as inflated; a quiet machine
should do better). The five-vertex row was measured again on 2026-11-10 at load average 4.3,
after short polygons moved to compiled loops (it was 12.7 ms).

| Scenario | Frame, median |
|---|---:|
| 10,000 `circle` calls | 6.8 ms |
| 10,000 `rect` calls | 7.3 ms |
| 1,000 five-vertex `shape` polygons | 5.0 ms |
| 2,000 bitmap glyphs | 1.8 ms |
| 10,000 `circles` (bulk) | 0.41 ms |
| 100,000 `circles` (bulk) | 1.8 ms |
| 200,000 `circles` (bulk) | 3.9 ms |
| 500 alternating SDF / custom-shape segments | 3.6 ms |
| 10,000 sprites of one texture | 8.2 ms |
| 1,000 sprites alternating two textures | 3.3 ms |
| One Fbo pass (10,000 circles in, one draw out) | 0.45 ms |
| A full-screen material (a 3-octave loop) | 0.35 ms |
| A static 1M-vertex `Vbo` | 1.4 ms |
| 4,096 instances of 12 floats, rewritten every frame | 0.53 ms |

The project goal is 10,000 immediate-mode shapes within 16.7 ms (60 fps), 200,000 bulk
circles, 10,000 sprites of one texture and 4,096 instances rewritten every frame within the
same budget; all pass (`--check` exits 0). Immediate calls cost about 0.65 µs each in
Python; bulk calls about 10-15 ns per shape. The other scripts in `bench/` time the agents
(`agents.py`, `agents_av.py`, `objects_vs_arrays.py`, `field_channels.py`), the sound engine
(`bench_sound.py`), shader calls (`shader_calls.py`) and the minds (`minds_probe.py`).

## Why these choices

Three ideas do all the drawing work: a `circle` call appends one small record to a batch
instead of touching the GPU; the whole batch is uploaded once at the end of the frame and
drawn in a handful of GPU calls; and each record is a signed distance field the GPU shades,
so edges are anti-aliased at any size and a circle costs a record, not a polygon of
triangles. Each idea was picked over an alternative, the backend on a benchmark and the
rest on the cost of a Python call. Knowing why tells you where Kiln is quick and where it
isn't.

- **OpenGL 4.1 through zengl, not Metal or WebGPU.** From Python, what limits a frame is
  the cost of each GPU call, not the GPU. On the M3 Pro development machine, 5,000 draw
  calls a frame cost 3.4–5.1 ms with zengl, 7.4–10.7 ms with moderngl, 4.7–9.9 ms with
  Metal driven directly from Python and 11.1–16.4 ms with wgpu-py; streaming a million
  vertices was a tie. Metal would have cost a second shader language and bought no per-call
  speed from Python. OpenGL 4.1 is the newest version macOS offers, so GLSL is what you
  write. The GL code stays in a few modules under `kiln.graphics`, so the backend can be
  swapped later without touching your sketches.
- **Records, not GPU calls.** One draw call per shape would put the per-call cost above
  on every circle. Applying the transform and appending a record costs about 0.65 µs in
  plain Python, so 10,000 calls fit in under 7 ms. The records are uploaded once, at the
  end of the frame (plus an extra flush if, say, you load or release a texture mid-frame),
  and never rewritten while an earlier draw still reads them, which would stall the GPU.
- **Signed distance fields, not triangles.** Cutting each shape into triangles on the CPU
  costs far more Python: in the table above a five-vertex polygon costs about 5 µs, a
  circle about 0.7 µs. A distance field costs one record whatever the size, and the GPU
  anti-aliases the edge for free. The cost moves to the pixels: a shape costs what it
  covers, which is why large ellipses are the dearest shape.
- **The transform rides in the record.** `with transform()`, `translate` and `rotate` change
  no GPU state, so they never split the batch.
- **Runs, in your order.** Records are drawn in the order you made them. A run of the same
  kind of draw is one GPU call, and a new run starts when the blend mode, the texture, the
  shader (or one of its uniforms) or the target Fbo changes, or when the kind changes (an
  SDF shape against a custom shape or a picture, say). A typical frame is a handful of GPU
  calls.
- **Nothing is compiled per frame.** Each shader program is compiled once. The pipeline for
  a combination of kind, blend, target, texture and shader is built when it is first
  drawn and reused after that.
- **Custom shapes are the exception.** Anything `with shape()` makes (curves, beziers, holes)
  has no distance field, so it is cut into triangles on the CPU: earcut for fills, a
  mitred strip for outlines. That is Kiln's slow path. In the table above, 1,000
  five-vertex polygons take 5.0 ms where 10,000 circles take 6.8 ms, and a self-crossing
  fill grows roughly with the square of its vertex count (about 11 ms at 300 vertices,
  30–40 ms at 600).
- **numpy for bulk, the GPU for more.** The bulk calls build every record with a few numpy
  operations, at 10 to 15 ns a shape. Past that, the work leaves Python altogether:
  [instancing](docs/tutorials/instancing.qmd) sends per-copy data once, and
  [GPGPU](docs/tutorials/gpgpu.qmd) simulations never come back to the CPU. Kiln's drawing
  needs only zengl, glfw, numpy, earcut and Pillow; numba compiles the agents' steps, the
  sound engine and the fill of short polygons. Nothing is built at install.

What this costs: a loop of single calls is bound by Python, so a framework compiled to
native code will run it faster, and self-crossing filled shapes are slow today. Kiln is
built to be quickest on many simple shapes, numpy arrays and work the GPU does by itself.
The [performance tutorial](docs/tutorials/performance.qmd) shows what that means for a
sketch.

## Docs and the rules the tests keep

Building the docs site, the freeze and adding a tutorial are in
[docs/README.md](docs/README.md). Two tests guard the prose: `tests/test_mentions.py`
allows other frameworks to be named only on their migration pages and in pointer lines
that link to them, and `tests/test_docs_themes.py` fails a Tutorials menu edited by hand,
since `docs/_themes.py` generates it. Prose is British (colour), API names are American
(`kiln.Color`), and the docs speak to you in the second person.
