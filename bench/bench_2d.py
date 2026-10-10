"""Benchmark Kiln's 2D drawing: full-frame time and Python record-build time.

Opens a real, visible window with vsync off for each scenario, runs warm-up
frames, then times N frames. "Full frame" is the time between the starts of
consecutive draw() calls (so it includes the GPU work, the upload and the
buffer swap); "build" is the time spent inside the drawing calls.

    uv run python bench/bench_2d.py [--frames 120] [--json out.json] [--check]

--check exits 1 if a plan gate fails: 10k draw_circle, 200k draw_circles and
4,096 instances with all 12 floats of each rewritten every frame must each
take at most 16.7 ms per frame (median). Run it on a quiet machine: the header
warns when the load average is above 2.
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
from kiln.window import GlfwWindow

GATE_MS = 16.7
SIZE = (800, 600)
LOAD_WARN = 2.0


class Scenario:
    """A named drawing workload. ``prepare`` builds the data once, outside the timing."""

    def __init__(self, name, prepare, gate=False):
        self.name, self.prepare, self.gate = name, prepare, gate


def circles_loop(n):
    def prepare():
        rng = np.random.default_rng(0)
        pts = rng.uniform(0, SIZE, (n, 2)).tolist()
        radii = rng.uniform(1, 4, n).tolist()

        def draw():
            kiln.set_color(255, 160, 60)
            for (x, y), r in zip(pts, radii, strict=True):
                kiln.draw_circle(x, y, r)

        return draw

    return prepare


def rectangles_loop(n):
    def prepare():
        rng = np.random.default_rng(1)
        rects = rng.uniform(0, (*SIZE, 12, 12), (n, 4)).tolist()

        def draw():
            kiln.set_color(80, 200, 255)
            for x, y, w, h in rects:
                kiln.draw_rectangle(x, y, w, h)

        return draw

    return prepare


def polygons_loop(n):
    def prepare():
        rng = np.random.default_rng(2)
        centres = rng.uniform(0, SIZE, (n, 2)).tolist()
        angles = [i * math.tau / 5 for i in range(5)]
        offsets = [(8 * math.cos(a), 8 * math.sin(a)) for a in angles]

        def draw():
            kiln.set_color(120, 255, 140)
            for cx, cy in centres:
                kiln.begin_shape()
                for dx, dy in offsets:
                    kiln.vertex(cx + dx, cy + dy)
                kiln.end_shape(True)

        return draw

    return prepare


def glyphs(n):
    def prepare():
        line = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghij"[:50].ljust(50, "x")
        text = "\n".join([line] * (n // 50))

        def draw():
            kiln.set_color(255, 255, 255)
            kiln.draw_bitmap_string(text, 2, 12)

        return draw

    return prepare


def circles_bulk(n):
    def prepare():
        rng = np.random.default_rng(3)
        xy = rng.uniform(0, SIZE, (n, 2))
        radius = rng.uniform(1, 4, n)

        def draw():
            kiln.draw_circles(xy, radius, (255, 160, 60))

        return draw

    return prepare


def segments(n):
    """Alternating SDF (circle) and mesh (polygon) draws: n segments in one frame."""

    def prepare():
        rng = np.random.default_rng(4)
        pts = rng.uniform(20, (SIZE[0] - 20, SIZE[1] - 20), (n, 2)).tolist()

        def draw():
            kiln.fill()
            for i, (x, y) in enumerate(pts):
                if i % 2 == 0:
                    kiln.set_color(255, 160, 60)
                    kiln.draw_circle(x, y, 6)
                else:
                    kiln.set_color(80, 200, 255)
                    kiln.begin_shape()
                    kiln.vertex(x - 6, y - 6)
                    kiln.vertex(x + 6, y - 6)
                    kiln.vertex(x, y + 6)
                    kiln.end_shape(True)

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
                vbo.set_attribute(name, values, divisor=1)
            with state["shader"]:
                vbo.draw()

        return draw

    return prepare


SCENARIOS = [
    Scenario("10k draw_circle", circles_loop(10_000), gate=True),
    Scenario("10k draw_rectangle", rectangles_loop(10_000)),
    Scenario("1k begin_shape polygons (5 vertices)", polygons_loop(1_000)),
    Scenario("2k bitmap glyphs", glyphs(2_000)),
    Scenario("10k draw_circles (bulk)", circles_bulk(10_000)),
    Scenario("100k draw_circles (bulk)", circles_bulk(100_000)),
    Scenario("200k draw_circles (bulk)", circles_bulk(200_000), gate=True),
    Scenario("500 alternating SDF/mesh segments", segments(500)),
    Scenario("4,096 instances x 12 floats, per frame", instanced_swarm(4096), gate=True),
]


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
    try:
        window.loop(app, frames=warmup + frames + 1)
    finally:
        window.close()
    # Frame k's time is the gap between draw starts k and k+1.
    full = np.diff(app.starts)[warmup:] * 1e3
    build = np.array(app.builds[warmup : warmup + frames]) * 1e3
    return {
        "name": scenario.name,
        "frame_median_ms": float(np.median(full)),
        "frame_p90_ms": float(np.percentile(full, 90)),
        "build_median_ms": float(statistics.median(build)),
        "gate": scenario.gate,
        "pass": bool(np.median(full) <= GATE_MS) if scenario.gate else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--frames", type=int, default=120, help="timed frames per scenario")
    parser.add_argument("--warmup", type=int, default=20, help="untimed frames per scenario")
    parser.add_argument("--json", metavar="FILE", help="also write the results here")
    parser.add_argument(
        "--check", action="store_true", help=f"exit 1 if a gate exceeds {GATE_MS} ms"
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

    results = []
    header = f"{'scenario':<40} {'frame med':>10} {'frame p90':>10} {'build med':>10}  gate"
    print(header)
    print("-" * len(header))
    for scenario in SCENARIOS:
        r = run_scenario(scenario, args.frames, args.warmup)
        results.append(r)
        gate = "" if r["pass"] is None else ("PASS" if r["pass"] else "FAIL")
        print(
            f"{r['name']:<40} {r['frame_median_ms']:>8.2f}ms {r['frame_p90_ms']:>8.2f}ms"
            f" {r['build_median_ms']:>8.2f}ms  {gate}"
        )

    failed = [r["name"] for r in results if r["pass"] is False]
    print(
        f"\ngate (<= {GATE_MS} ms median frame): "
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
