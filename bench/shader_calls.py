"""Benchmark Kiln's shader uniform sets: microseconds per ``shader[name] = value``.

Draws 200 rectangles a frame with one material, setting 10 uniforms before each, for 200
frames in a hidden window. The sets are timed by kind: a changing scalar, vec and
float[32] array (tuple of floats), a changing array given as a numpy array, and the same
three kinds left at the value already set.

    KILN_BACKGROUND=1 uv run python bench/shader_calls.py [--frames 200] [--draws 200]
"""

import argparse
import statistics
import time

import numpy as np

import kiln
from kiln.testing import render_frames

MATERIAL = """
uniform float f0, f1, f2, fs;
uniform vec2 v2a, v2s;
uniform vec3 v3a, v3s;
uniform float arr[32];
uniform float arrs[32];
vec4 shade(Material m) {
    float k = f0 + f1 + f2 + fs + v2a.x + v2s.y + v3a.z + v3s.x + arr[3] + arrs[5];
    return vec4(vec3(fract(k)), m.color.a);
}
"""
KINDS = ("scalar", "vec", "array", "array (numpy)", "unchanged scalar", "unchanged vec",
         "unchanged array")  # fmt: skip


class Bench(kiln.App):
    def __init__(self, draws, frames):
        rng = np.random.default_rng(0)
        self.draws, self.frames = draws, frames
        shape = (frames, draws)
        self.scalars = rng.random((*shape, 3)).tolist()
        self.vec2s = [[tuple(v) for v in f] for f in rng.random((*shape, 2)).tolist()]
        self.vec3s = [[tuple(v) for v in f] for f in rng.random((*shape, 3)).tolist()]
        self.arrays = [[tuple(v) for v in f] for f in rng.random((*shape, 32)).tolist()]
        self.np_arrays = rng.random((*shape, 32)).astype("f4")
        self.same_array = tuple(rng.random(32).tolist())
        self.frame = 0
        self.times = {k: 0 for k in KINDS}
        self.sets = {k: 0 for k in KINDS}
        self.frame_ms = []

    def setup(self):
        self.shader = kiln.Shader(MATERIAL)

    def draw(self):
        t0 = time.perf_counter_ns()
        s, clock = self.shader, time.perf_counter_ns
        times, i = self.times, self.frame
        if i >= self.frames:
            return
        with s:
            for d in range(self.draws):
                f0, f1, f2 = self.scalars[i][d]
                t = clock()
                s["f0"] = f0
                s["f1"] = f1
                s["f2"] = f2
                times["scalar"] += clock() - t
                t = clock()
                s["v2a"] = self.vec2s[i][d]
                s["v3a"] = self.vec3s[i][d]
                times["vec"] += clock() - t
                t = clock()
                s["arr"] = self.arrays[i][d]
                times["array"] += clock() - t
                t = clock()
                s["arr"] = self.np_arrays[i, d]
                times["array (numpy)"] += clock() - t
                t = clock()
                s["fs"] = 0.5
                times["unchanged scalar"] += clock() - t
                t = clock()
                s["v2s"] = (0.25, 0.75)
                s["v3s"] = (0.1, 0.2, 0.3)
                times["unchanged vec"] += clock() - t
                t = clock()
                s["arrs"] = self.same_array
                times["unchanged array"] += clock() - t
                kiln.rect(d % 20 * 8, d // 20 * 8, 6, 6)
        if i:
            self.frame_ms.append((time.perf_counter_ns() - t0) / 1e6)
        self.frame += 1


# Sets per draw by kind, to turn the totals into per-set figures.
PER_DRAW = {"scalar": 3, "vec": 2, "array": 1, "array (numpy)": 1, "unchanged scalar": 1,
            "unchanged vec": 2, "unchanged array": 1}  # fmt: skip


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--frames", type=int, default=200)
    parser.add_argument("--draws", type=int, default=200)
    args = parser.parse_args()
    app = Bench(args.draws, args.frames + 1)
    render_frames(app, frames=args.frames + 1, size=(200, 200))
    n = args.frames  # frame 0 warms up and is not timed per kind below
    total_ns = total_sets = 0
    for kind in KINDS:
        sets = PER_DRAW[kind] * args.draws * (args.frames + 1)
        total_ns += app.times[kind]
        total_sets += sets
        print(f"{kind:>18}: {app.times[kind] / sets / 1e3:7.3f} us per set")
    print(f"{'all sets':>18}: {total_ns / total_sets / 1e3:7.3f} us per set")
    print(f"{'frame':>18}: {statistics.median(app.frame_ms):7.2f} ms median over {n} frames")


if __name__ == "__main__":
    main()
