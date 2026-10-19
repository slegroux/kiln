"""Benchmark ``agents.Field`` over 1, 3 and 27 channels on a 160x100 grid.

Times ``step`` (carried by a flow, with decay) and ``deposit`` (2000 points), and
shows the 27-channel time against the 3-channel one. No window.

    KILN_BACKGROUND=1 uv run python bench/field_channels.py [--runs 300]
"""

import argparse
import statistics
import time

import numpy as np

from kiln import agents

SHAPE, EXTENT, POINTS = (160, 100), (1600.0, 1000.0), 2000


def median_ms(fn, runs: int) -> float:
    for _ in range(10):
        fn()
    times = []
    for _ in range(runs):
        t = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t)
    return statistics.median(times) * 1e3


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=300)
    runs = ap.parse_args().runs
    rng = np.random.default_rng(0)
    pos = rng.uniform(0, EXTENT, (POINTS, 2))
    flow = agents.FlowField(SHAPE, extent=EXTENT)
    flow.fill_noise(4.0)
    ms = {}
    for c in (1, 3, 27):
        field = agents.Field(SHAPE, extent=EXTENT, decay=0.5, channels=c)
        amount = np.ones((POINTS, c)) if c > 1 else np.ones(POINTS)
        ms[c] = (
            median_ms(lambda f=field: f.step(1 / 60, flow=flow), runs),
            median_ms(lambda f=field, a=amount: f.deposit(pos, a), runs),
        )
        print(f"{c:3d} channels: step {ms[c][0]:.3f} ms, deposit {ms[c][1]:.3f} ms")
    print(
        f"27 vs 3 channels: step x{ms[27][0] / ms[3][0]:.2f}, deposit x{ms[27][1] / ms[3][1]:.2f}"
    )


if __name__ == "__main__":
    main()
