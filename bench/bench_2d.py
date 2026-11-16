"""Benchmark Kiln's 2D drawing: full-frame time and Python record-build time.

Opens a real, visible window with vsync off for each scenario, runs warm-up
frames, then times N frames. "Full frame" is the time between the starts of
consecutive draw() calls (so it includes the GPU work, the upload and the
buffer swap); "build" is the time spent inside the drawing calls.

    uv run python bench/bench_2d.py [--frames 120] [--json out.json] [--check]

--check exits 1 if a plan gate fails: 10k circle, 200k circles, 10k
same-texture sprites, 10k sprites in one kiln.images call and 4,096 instances with all 12
floats of each rewritten every frame must each take at most 16.7 ms per frame (median), and
the same 10k circle filled and stroked (set_stroke_color) at most twice as long as
filled only. The 200k bulk circles with a stroke are reported next to the
unstroked ones with their ratio, not gated. The Fbo, material, Vbo and
two-texture scenarios are reported but not gated. ``spheres_10k`` (10,000 spheres in one
kiln.spheres call inside a camera) is reported, not gated. The "gui panel, 40 widgets" scenario
draws a few hundred circles under one Gui panel of 40 controls (every kind); it gates the
CPU the panel adds per frame (the time in the GUI layer's draw, which includes the
presentation-image copy, reported separately) at most GUI_GATE_MS (1.0 ms) and its
extra draw segments at most 4. The CPU figure is the minimum of GUI_RUNS (3) medians, each a
separate run of the scenario, which filters out a busy moment. --check is meant for an idle
machine: the header warns when the load average is above 2, and then no gate is trustworthy.
"""

import argparse
import json
import math
import os
import statistics
import sys
import time

import numpy as np

import kiln
from kiln._window import GlfwWindow

GATE_MS = 16.7
# A scenario with ``relative_to`` passes when its median frame is at most this
# many times the named scenario's.
RATIO_GATE = 2.0
SIZE = (800, 600)
LOAD_WARN = 2.0
# The most CPU a 40-widget panel may add to a frame (median), and the most extra draw
# segments with its popups closed.
GUI_GATE_MS = 1.0
GUI_GATE_SEGMENTS = 4
GUI_RUNS = 3  # the panel scenario runs this many times; its gate takes the lowest median


class Scenario:
    """A named drawing workload. ``prepare`` builds the data once, outside the timing.

    ``gate`` gates its median frame at GATE_MS; ``relative_to`` (a scenario
    name) gates it at RATIO_GATE times that scenario's instead, or, with
    ``report_only``, just reports the ratio.
    """

    def __init__(
        self, name, prepare, gate=False, relative_to=None, report_only=False, measure_gui=False
    ):
        self.name, self.prepare, self.gate = name, prepare, gate
        self.relative_to, self.report_only = relative_to, report_only
        self.measure_gui = measure_gui  # time the Gui layer's draw and count its segments


def circles_loop(n):
    def prepare():
        rng = np.random.default_rng(0)
        pts = rng.uniform(0, SIZE, (n, 2)).tolist()
        radii = rng.uniform(1, 4, n).tolist()

        def draw():
            kiln.fill(255, 160, 60)
            for (x, y), r in zip(pts, radii, strict=True):
                kiln.circle(x, y, r)

        return draw

    return prepare


def stroked_circles_loop(n):
    """``circles_loop``'s circles, filled and outlined in a stroke colour."""
    filled = circles_loop(n)

    def prepare():
        draw = filled()

        def stroked():
            kiln.stroke(40, 20, 10)
            draw()
            kiln.stroke(None)

        return stroked

    return prepare


def rectangles_loop(n):
    def prepare():
        rng = np.random.default_rng(1)
        rects = rng.uniform(0, (*SIZE, 12, 12), (n, 4)).tolist()

        def draw():
            kiln.fill(80, 200, 255)
            for x, y, w, h in rects:
                kiln.rect(x, y, w, h)

        return draw

    return prepare


def polygons_loop(n):
    def prepare():
        rng = np.random.default_rng(2)
        centres = rng.uniform(0, SIZE, (n, 2)).tolist()
        angles = [i * math.tau / 5 for i in range(5)]
        offsets = [(8 * math.cos(a), 8 * math.sin(a)) for a in angles]

        def draw():
            kiln.fill(120, 255, 140)
            for cx, cy in centres:
                with kiln.shape(close=True):
                    for dx, dy in offsets:
                        kiln.vertex(cx + dx, cy + dy)

        return draw

    return prepare


def glyphs(n):
    def prepare():
        line = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghij"[:50].ljust(50, "x")
        text = "\n".join([line] * (n // 50))

        def draw():
            kiln.fill(255, 255, 255)
            kiln.text(text, 2, 12)

        return draw

    return prepare


def circles_bulk(n):
    def prepare():
        rng = np.random.default_rng(3)
        xy = rng.uniform(0, SIZE, (n, 2))
        radius = rng.uniform(1, 4, n)

        def draw():
            kiln.circles(xy, radius, (255, 160, 60))

        return draw

    return prepare


def stroked_circles_bulk(n):
    """``circles_bulk``'s circles, filled and outlined in a stroke colour."""
    filled = circles_bulk(n)

    def prepare():
        draw = filled()

        def stroked():
            kiln.stroke(40, 20, 10)
            draw()
            kiln.stroke(None)

        return stroked

    return prepare


def segments(n):
    """Alternating SDF (circle) and mesh (polygon) draws: n segments in one frame."""

    def prepare():
        rng = np.random.default_rng(4)
        pts = rng.uniform(20, (SIZE[0] - 20, SIZE[1] - 20), (n, 2)).tolist()

        def draw():
            for i, (x, y) in enumerate(pts):
                if i % 2 == 0:
                    kiln.fill(255, 160, 60)
                    kiln.circle(x, y, 6)
                else:
                    kiln.fill(80, 200, 255)
                    with kiln.shape(close=True):
                        kiln.vertex(x - 6, y - 6)
                        kiln.vertex(x + 6, y - 6)
                        kiln.vertex(x, y + 6)

        return draw

    return prepare


SWARM_VERTEX = """
in vec4 position;
in vec2 center;
in float size;
in float angle;
in vec4 tint;
in float phase;
in vec3 shape;
uniform mat4 modelViewProjectionMatrix;
out vec4 v_color;
void main() {
    vec2 p = position.xy * vec2(shape.x, 1.0);
    p.y += shape.y * sin(phase + p.x * 3.0);
    float c = cos(angle), s = sin(angle);
    p = mat2(c, s, -s, c) * p * size + center;
    v_color = vec4(tint.rgb * (0.6 + 0.4 * shape.z), tint.a);
    gl_Position = modelViewProjectionMatrix * vec4(p, 0.0, 1.0);
}
"""
SWARM_FRAGMENT = "in vec4 v_color;\nout vec4 fragColor;\nvoid main() { fragColor = v_color; }"


def instanced_swarm(n):
    """n instanced creatures, all 12 floats of each (6 attributes) rewritten every frame."""

    def prepare():
        rng = np.random.default_rng(5)
        t = np.linspace(0, 2 * np.pi, 8, endpoint=False)
        outline = np.vstack(([0, 0], np.column_stack((np.cos(t) * 1.4, 0.5 * np.sin(t)))))
        fan = np.array([(0, 1 + i, 1 + (i + 1) % 8) for i in range(8)]).ravel()
        data = {
            "center": rng.uniform(0, SIZE, (n, 2)),
            "size": rng.uniform(3, 6, n),
            "angle": rng.uniform(0, 2 * np.pi, n),
            "tint": np.column_stack((rng.uniform(0.3, 1, (n, 3)), np.full(n, 0.9))),
            "phase": rng.uniform(0, 2 * np.pi, n),
            "shape": rng.uniform(0.2, 1.2, (n, 3)),
        }
        velocity = rng.normal(0, 1.5, (n, 2))
        state = {}

        def draw():
            if not state:  # GPU objects need the window, which opens after prepare
                state["vbo"] = kiln.Vbo(vertices=outline, indices=fan, instance_attributes=data)
                state["shader"] = kiln.Shader(vertex=SWARM_VERTEX, fragment=SWARM_FRAGMENT)
            data["center"] = (data["center"] + velocity) % SIZE
            data["angle"] = np.arctan2(velocity[:, 1], velocity[:, 0])
            data["phase"] = data["phase"] + 0.2
            data["size"] = 3 + 1.5 * (1 + np.sin(data["phase"] * 0.3))
            data["tint"][:, 3] = 0.6 + 0.3 * np.cos(data["phase"])
            data["shape"][:, 1] = 0.3 * np.sin(data["phase"] * 0.5)
            vbo = state["vbo"]
            for name, values in data.items():
                vbo.upload_attribute(name, values, divisor=1)
            with state["shader"]:
                vbo.draw()

        return draw

    return prepare


def soft_dot():
    """A 64 x 64 white dot that fades to transparent at its rim, anti-aliased."""
    y, x = np.mgrid[-1:1:64j, -1:1:64j]
    pixels = np.full((64, 64, 4), 255, np.uint8)
    pixels[..., 3] = 255 * np.clip(1.6 * (1 - np.hypot(x, y)), 0, 1)
    return pixels


def sprites(n, textures):
    """n sprites drawn one by one, cycling through ``textures`` soft dots of different tints."""

    def prepare():
        rng = np.random.default_rng(6)
        pts = rng.uniform(0, SIZE, (n, 2)).tolist()
        state = {}

        def draw():
            if not state:  # an Image is sent to the GPU by the window that draws it
                state["images"] = [
                    kiln.Image.from_pixels(soft_dot() // (k + 1)) for k in range(textures)
                ]
            images = state["images"]
            kiln.tint(255, 200, 120)
            for i, (x, y) in enumerate(pts):
                images[i % textures].draw(x - 4, y - 4, 8, 8)

        return draw

    return prepare


def sprites_bulk(n):
    """n sprites in one ``kiln.images`` call, each with its own size, angle and tint."""

    def prepare():
        rng = np.random.default_rng(6)
        xy = rng.uniform(0, SIZE, (n, 2))
        size = rng.uniform(6, 14, n)
        angle = rng.uniform(0, math.tau, n)
        tints = rng.integers(0, 256, (n, 4)).astype(float)
        state = {}

        def draw():
            if not state:  # an Image is sent to the GPU by the window that draws it
                state["image"] = kiln.Image.from_pixels(soft_dot())
            kiln.images(state["image"], xy, size, angle, tints)

        return draw

    return prepare


def sprites_bulk_same(n):
    """The ``sprites`` workload in one ``kiln.images`` call: 8x8, upright, one tint."""

    def prepare():
        pts = np.random.default_rng(6).uniform(0, SIZE, (n, 2))
        state = {}

        def draw():
            if not state:
                state["image"] = kiln.Image.from_pixels(soft_dot())
            kiln.tint(255, 200, 120)
            kiln.images(state["image"], pts, 8)

        return draw

    return prepare


def sprites_bent(n):
    """n sprites in one ``kiln.images`` call, each wave-bent with its own phase and amp."""

    def prepare():
        rng = np.random.default_rng(6)
        xy = rng.uniform(0, SIZE, (n, 2))
        size = rng.uniform(30, 60, n)
        angle = rng.uniform(0, math.tau, n)
        phase = rng.uniform(0, math.tau, n)
        amp = rng.uniform(0.2, 1.0, n)
        state = {}

        def draw():
            if not state:
                state["image"] = kiln.Image.from_pixels(soft_dot())
            kiln.images(state["image"], xy, size, angle, None, "wave", phase, amp)

        return draw

    return prepare


def fbo_pass(n):
    """One Fbo pass: n circles drawn into an Fbo, which is then drawn full-window."""

    def prepare():
        rng = np.random.default_rng(7)
        xy = rng.uniform(0, SIZE, (n, 2))
        radius = rng.uniform(2, 6, n)
        state = {}

        def draw():
            if not state:
                state["fbo"] = kiln.Fbo(*SIZE)
            with state["fbo"]:
                kiln.clear(10, 10, 20, 255)
                kiln.circles(xy, radius, (255, 160, 60))
            kiln.fill(255)
            state["fbo"].draw(0, 0)

        return draw

    return prepare


def spheres_bulk(n, detail=8):
    """n spheres through one kiln.spheres call inside a camera (3D; 48 triangles each at 8)."""

    def prepare():
        rng = np.random.default_rng(11)
        xyz = rng.uniform(-300, 300, (n, 3))
        radius = rng.uniform(3, 8, n)
        colors = rng.integers(80, 256, (n, 3))
        camera = kiln.Camera()

        def draw():
            with camera:
                kiln.spheres(xyz, radius, colors, detail=detail)

        return draw

    return prepare


RIPPLES = """
vec3 palette(float t) {
    return 0.5 + 0.5 * cos(6.28318 * (t + vec3(0.0, 0.33, 0.67)));
}
vec4 shade(Material m) {
    vec2 p = (2.0 * m.position - m.resolution) / m.resolution.y;
    vec3 c = vec3(0.0);
    for (float i = 0.0; i < 3.0; i++) {
        p = fract(p * 1.5) - 0.5;
        float d = length(p) * exp(-length(m.uv - 0.5));
        d = abs(sin(d * 8.0 + m.time * 1.5)) / 8.0;
        c += palette(length(m.uv - 0.5) + i * 0.4 + m.time * 0.2) * pow(0.012 / d, 1.2);
    }
    return vec4(c, 1.0);
}
"""


def full_screen_material():
    """One window-sized rectangle through a material with a three-octave loop per pixel."""

    def prepare():
        state = {}

        def draw():
            if not state:
                state["shader"] = kiln.Shader(RIPPLES)
            with state["shader"]:
                kiln.rect(0, 0, *SIZE)

        return draw

    return prepare


def static_vbo(vertices):
    """A Vbo of ``vertices`` vertices (small triangles) uploaded once, drawn every frame."""

    def prepare():
        rng = np.random.default_rng(8)
        centres = rng.uniform(0, SIZE, (vertices // 3, 2))
        corners = np.array([(-3, -2), (3, -2), (0, 3)], float)
        xy = (centres[:, None, :] + corners[None]).reshape(-1, 2)
        colors = np.repeat(rng.uniform(80, 255, (vertices // 3, 4)), 3, axis=0)
        colors[:, 3] = 120
        state = {}

        def draw():
            if not state:
                state["vbo"] = kiln.Vbo(vertices=xy, colors=colors)
            kiln.fill(255)
            state["vbo"].draw()

        return draw

    return prepare


def build_panel(gui):
    """Fills ``gui`` with 40 controls of every kind: folders, monitors, a knobs row and the sound
    widgets."""
    gui.slider("speed", 0.5, 0.0, 1.0)
    gui.slider("size", 40.0, 1.0, 200.0)
    gui.slider("count", 12, 1, 64)  # int sliders
    gui.slider("steps", 8, 1, 32)
    gui.toggle("paused", False)
    gui.toggle("trails", True)
    gui.button("reset", lambda: None)
    gui.button("save", lambda: None)
    gui.label("fps", "60")
    gui.label("note", "hello")
    gui.color("fill", (255, 122, 69))
    gui.color("stroke", (40, 20, 10, 200))
    gui.xy("offset", (0.0, 0.0))
    gui.range("band", (0.2, 0.8), 0.0, 1.0)
    gui.range("window", (10.0, 90.0), 0.0, 100.0)
    gui.choice("shape", ("dots", "dashes", "rings"))  # segmented
    gui.choice("mode", ("a", "b", "c", "d"))
    gui.choice("palette", ("Ember", "Ocean", "Moss", "Mono", "Sunset"))  # dropdowns
    gui.choice("blend", ("alpha", "add", "multiply", "screen", "none"))
    gui.text("title", "Kiln")
    gui.text("caption", "a panel")
    gui.knobs(("a", 0.5, 0.0, 1.0), ("b", 0.5, 0.0, 1.0), ("c", 3, 0, 9), ("d", 0.25, 0.0, 1.0))
    t = [0.0]

    def wave():
        t[0] += 0.05
        return math.sin(t[0])

    gui.graph("wave", wave, -1.0, 1.0)
    gui.meter("level", lambda: 0.5 + 0.4 * math.sin(time.perf_counter() * 5))
    gui.meter("peak", lambda: 0.3)
    # The sound widgets: five rows in place of five plain ones, so the panel stays at 40 controls.
    gui.steps("pattern", ["kick", "snare", "hat", "clap", "tom", "rim", "bass", "lead"], 16)
    spectrum_rng = np.random.default_rng(3)
    bins = spectrum_rng.uniform(0.0, 1.0, 64)
    gui.spectrum("bands", lambda: bins)
    scope_wave = np.sin(np.linspace(0.0, 12.0, 512))
    gui.scope("wave512", lambda: scope_wave)
    gui.keyboard("keys", "C3", 2)
    gui.pads("pads", 4, 4)
    with gui.folder("Flow"):
        gui.slider("flow speed", 0.5, 0.0, 1.0)
        gui.toggle("flow on", True)
    with gui.folder("Look"):
        gui.slider("hue", 0.5, 0.0, 1.0)
    with gui.folder("Misc"):
        gui.label("version", "1.0")


def gui_panel(with_panel):
    """A few hundred circles, with (or without) one Gui panel of 40 widgets over them."""
    art = circles_loop(300)

    def prepare():
        draw_art = art()
        state = {}

        def draw():
            if with_panel and not state:  # a Gui needs the running window
                state["gui"] = kiln.Gui("Controls", 16, 16, 260)
                build_panel(state["gui"])
            draw_art()

        return draw

    return prepare


SCENARIOS = [
    Scenario("10k circle", circles_loop(10_000), gate=True),
    Scenario("10k circle + stroke", stroked_circles_loop(10_000), relative_to="10k circle"),
    Scenario("10k rect", rectangles_loop(10_000)),
    Scenario("1k shape() polygons (5 vertices)", polygons_loop(1_000)),
    Scenario("2k bitmap glyphs", glyphs(2_000)),
    Scenario("10k circles (bulk)", circles_bulk(10_000)),
    Scenario("100k circles (bulk)", circles_bulk(100_000)),
    Scenario("200k circles (bulk)", circles_bulk(200_000), gate=True),
    Scenario(
        "200k circles (bulk) + stroke",
        stroked_circles_bulk(200_000),
        relative_to="200k circles (bulk)",
        report_only=True,
    ),
    Scenario("500 alternating SDF/mesh segments", segments(500)),
    Scenario("10k same-texture sprites", sprites(10_000, 1), gate=True),
    Scenario("10k sprites, one images() call", sprites_bulk(10_000), gate=True),
    Scenario("10k sprites, images() as the loop draws", sprites_bulk_same(10_000)),
    Scenario("2k bent sprites, one images() call", sprites_bent(2_000), gate=True),
    Scenario("1k sprites alternating 2 textures", sprites(1_000, 2)),
    Scenario("1 Fbo pass (10k circles in, 1 draw out)", fbo_pass(10_000)),
    Scenario("full-screen material (3-octave loop)", full_screen_material()),
    Scenario("1M-vertex static Vbo", static_vbo(999_999)),
    Scenario("4,096 instances x 12 floats, per frame", instanced_swarm(4096), gate=True),
    Scenario("gui sketch, no panel (300 circles)", gui_panel(False)),
    Scenario("gui panel, 40 widgets", gui_panel(True), measure_gui=True),
    Scenario("spheres_10k", spheres_bulk(10_000)),
]


def time_gui_layer(window):
    """Wraps the window's GUI layer to time its draw and the overlay's copy, count its segments.

    Returns three lists the loop fills, one entry per frame the layer drew: the whole
    ``draw`` in seconds, the presentation-image copy (``begin_overlay``) in seconds, and the
    overlay's segment count.
    """
    layer, renderer = window.gui_layer, window.renderer
    total, copy, segs = [], [], []
    draw, begin, end = layer.draw, renderer.begin_overlay, renderer.end_overlay

    def timed_draw():
        t = time.perf_counter()
        draw()
        total.append(time.perf_counter() - t)

    def timed_begin():
        t = time.perf_counter()
        begin()
        copy.append(time.perf_counter() - t)

    def counted_end():
        segs.append(len(renderer.segments))
        end()

    layer.draw, renderer.begin_overlay, renderer.end_overlay = timed_draw, timed_begin, counted_end
    return total, copy, segs


class Timed(kiln.App):
    def __init__(self, draw_fn):
        self.draw_fn = draw_fn
        self.starts, self.builds = [], []

    def draw(self):
        self.starts.append(time.perf_counter())
        kiln.background(10, 10, 20)
        t = time.perf_counter()
        self.draw_fn()
        self.builds.append(time.perf_counter() - t)


def run_scenario(scenario, frames, warmup):
    """Returns the median and p90 full-frame ms, and the median record-build ms."""
    app = Timed(scenario.prepare())
    window = GlfwWindow(*SIZE, title=f"bench: {scenario.name}", vsync=False)
    gui = time_gui_layer(window) if scenario.measure_gui else None
    try:
        window.loop(app, frames=warmup + frames + 1)
    finally:
        window.close()
    # Frame k's time is the gap between draw starts k and k+1.
    full = np.diff(app.starts)[warmup:] * 1e3
    build = np.array(app.builds[warmup : warmup + frames]) * 1e3
    result = {
        "name": scenario.name,
        "frame_median_ms": float(np.median(full)),
        "frame_p90_ms": float(np.percentile(full, 90)),
        "build_median_ms": float(statistics.median(build)),
        "gate": scenario.gate,
        "pass": bool(np.median(full) <= GATE_MS) if scenario.gate else None,
    }
    if gui is not None:
        total, copy, segs = gui
        # The layer first draws on frame 0; skip the warm-up (font atlas builds) frames.
        added = np.array(total[warmup : warmup + frames]) * 1e3
        result["gui_ms_median"] = float(np.median(added))
        result["gui_copy_ms_median"] = float(np.median(np.array(copy[warmup:]) * 1e3))
        result["gui_segments"] = int(max(segs[warmup:]))
        result["gate"] = True
        result["pass"] = bool(
            result["gui_ms_median"] <= GUI_GATE_MS and result["gui_segments"] <= GUI_GATE_SEGMENTS
        )
    return result


def run_gui_scenario(scenario, frames, warmup):
    """Runs the panel scenario GUI_RUNS times; the result of the run with the lowest median."""
    runs = [run_scenario(scenario, frames, warmup) for _ in range(GUI_RUNS)]
    best = min(runs, key=lambda r: r["gui_ms_median"])
    best["gui_ms_runs"] = [r["gui_ms_median"] for r in runs]
    best["gui_segments"] = max(r["gui_segments"] for r in runs)
    best["pass"] = bool(
        best["gui_ms_median"] <= GUI_GATE_MS and best["gui_segments"] <= GUI_GATE_SEGMENTS
    )
    return best


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--frames", type=int, default=120, help="timed frames per scenario")
    parser.add_argument("--warmup", type=int, default=20, help="untimed frames per scenario")
    parser.add_argument("--json", metavar="FILE", help="also write the results here")
    parser.add_argument(
        "--check", action="store_true", help="exit 1 if a gate fails (see the module docstring)"
    )
    args = parser.parse_args()

    load = os.getloadavg()
    print(f"Kiln 2D benchmark, {SIZE[0]}x{SIZE[1]} visible window, vsync off")
    print(f"load average: {load[0]:.2f} {load[1]:.2f} {load[2]:.2f}  (cpus: {os.cpu_count()})")
    if load[0] > LOAD_WARN:
        print(
            f"WARNING: load average above {LOAD_WARN}: numbers are inflated, do not trust the gate."
        )
    print(f"{args.frames} timed frames after {args.warmup} warm-up frames each\n")

    header = f"{'scenario':<40} {'frame med':>10} {'frame p90':>10} {'build med':>10}  gate"
    print(header)
    print("-" * len(header))
    results, by_name, notes = [], {}, []
    for scenario in SCENARIOS:
        run = run_gui_scenario if scenario.measure_gui else run_scenario
        r = run(scenario, args.frames, args.warmup)
        results.append(r)
        by_name[r["name"]] = r
        if scenario.relative_to is not None:  # its reference always comes first
            reference = by_name[scenario.relative_to]
            r["ratio"] = r["frame_median_ms"] / reference["frame_median_ms"]
            build = r["build_median_ms"] / reference["build_median_ms"]
            if scenario.report_only:
                verdict = "reported, not gated"
            else:
                r["gate"] = True
                r["pass"] = bool(r["ratio"] <= RATIO_GATE)
                verdict = f"gate <= {RATIO_GATE}x: {'PASS' if r['pass'] else 'FAIL'}"
            notes.append(
                f"{r['name']}: frame {r['ratio']:.2f}x {scenario.relative_to} ({verdict}); "
                f"build {build:.2f}x"
            )
        gate = "" if r["pass"] is None else ("PASS" if r["pass"] else "FAIL")
        if "gui_ms_median" in r:
            base = by_name["gui sketch, no panel (300 circles)"]["frame_median_ms"]
            notes.append(
                f"{r['name']}: the panel adds {r['gui_ms_median']:.3f} ms CPU per frame "
                f"(lowest of {GUI_RUNS} medians: "
                f"{', '.join(f'{m:.3f}' for m in r['gui_ms_runs'])}) "
                f"(gate <= {GUI_GATE_MS} ms), of which the presentation-image copy is "
                f"{r['gui_copy_ms_median']:.3f} ms; {r['gui_segments']} extra segments "
                f"(gate <= {GUI_GATE_SEGMENTS}); full frame {r['frame_median_ms'] - base:+.2f} ms "
                f"against the same sketch without it"
            )
            gate = f"{r['gui_ms_median']:.2f}ms {gate}"
        if "ratio" in r:
            gate = f"{r['ratio']:.2f}x {gate}".strip()
        print(
            f"{r['name']:<40} {r['frame_median_ms']:>8.2f}ms {r['frame_p90_ms']:>8.2f}ms"
            f" {r['build_median_ms']:>8.2f}ms  {gate}"
        )
    print()
    for note in notes:
        print(note)

    failed = [r["name"] for r in results if r["pass"] is False]
    print(
        f"\ngate (<= {GATE_MS} ms median frame, the ratio above, or the GUI panel's): "
        + ("FAIL: " + ", ".join(failed) if failed else "PASS")
    )
    if args.json:
        payload = {"load_average": load, "size": SIZE, "frames": args.frames, "results": results}
        with open(args.json, "w") as f:
            json.dump(payload, f, indent=2)
    if args.check and failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
