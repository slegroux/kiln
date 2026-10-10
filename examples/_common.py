"""Shared by the examples: a ``--frames N`` flag on top of ``kiln.run``."""

import argparse

import kiln


def run_example(app: kiln.App, width: int, height: int, title: str) -> None:
    """Runs ``app`` until the window closes, or for ``--frames N`` frames, then exits."""
    parser = argparse.ArgumentParser(description=title)
    parser.add_argument("--frames", type=int, help="render this many frames, then exit")
    frames = parser.parse_args().frames
    kiln.run(app, width, height, title=title, frames=frames)
