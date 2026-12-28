"""Shared by the examples: the ``--frames N`` and ``--still PATH`` flags on top of ``kiln.run``."""

import argparse
import os

import numpy as np

import kiln


def run_example(app: kiln.App, width: int, height: int, title: str) -> None:
    """Runs ``app`` until the window closes, or for ``--frames N`` frames, then exits.

    With ``--still PATH`` no window is shown: the frames are rendered at 60 a second by the
    frame count, and the last one is saved to ``PATH``.
    """
    parser = argparse.ArgumentParser(description=title)
    parser.add_argument("--frames", type=int, help="render this many frames, then exit")
    parser.add_argument("--still", help="render --frames frames unseen, save the last one here")
    args = parser.parse_args()
    if args.still:
        from PIL import Image

        from kiln.testing import render_frames

        pixels = render_frames(app, args.frames or 1, (width, height), fps=60)
        Image.fromarray(pixels).save(args.still)
        return
    kiln.run(app, width, height, title=title, frames=args.frames)


def midi_or_fake(kind: str):
    """Returns None when a MIDI ``kind`` ("inputs" or "outputs") port exists; else a fake backend.

    ``KILN_MIDI_BACKEND=fake`` asks for the fake one even with ports.

    With no port, or without the midi extra (``pip install "kiln-gl[midi]"``), it prints
    a line and installs ``kiln``'s fake backend: the example then plays a scripted
    performance on it (``backend.inject(...)`` is the controller) so it runs anywhere.
    """
    from kiln import midi

    try:
        found = getattr(midi, kind)()
    except ImportError:
        found = []
    if found and os.environ.get("KILN_MIDI_BACKEND") != "fake":
        return None
    from kiln._midi_fake import install

    print(f"no MIDI {kind} found (or no midi extra): using a fake one that plays itself")
    return install()


def spike_trains(
    rng: np.random.Generator,
    k: int,
    seconds: float,
    bursts: float = 0.4,
    spikes: int = 4,
    gap: float = 0.12,
) -> list[np.ndarray]:
    """``k`` seeded spike trains of ``seconds`` each, for ``agents.heard``: bursts of spikes.

    Each train starts a burst at random, ``bursts`` of them a second on average (a Poisson
    process), and each burst is ``spikes`` spikes about ``gap`` seconds apart: the bursting
    of a neuron culture, standing in for a recording. The same ``rng`` state gives the same
    trains.
    """
    trains = []
    for _ in range(k):
        starts = np.cumsum(rng.exponential(1 / bursts, int(bursts * seconds * 1.5) + 16))
        starts = starts[starts < seconds]
        inside = starts[:, None] + np.cumsum(rng.exponential(gap, (len(starts), spikes)), axis=1)
        times = np.sort(inside.ravel())
        trains.append(times[times < seconds])
    return trains
