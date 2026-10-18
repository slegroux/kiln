"""Shared by the examples: a ``--frames N`` flag on top of ``kiln.run``."""

import argparse
import os

import kiln


def run_example(app: kiln.App, width: int, height: int, title: str) -> None:
    """Runs ``app`` until the window closes, or for ``--frames N`` frames, then exits."""
    parser = argparse.ArgumentParser(description=title)
    parser.add_argument("--frames", type=int, help="render this many frames, then exit")
    frames = parser.parse_args().frames
    kiln.run(app, width, height, title=title, frames=frames)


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
