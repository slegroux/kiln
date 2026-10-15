"""Renders ``docs/assets/sounds/pluck.flac``, the file the sound tutorial's ``Sample`` plays.

Kiln's own Pluck (E4) through a Reverb, rendered offline: one second at 48 kHz, faded to
silence, peaking at -6 dBFS, saved as 16-bit mono FLAC. Run it from the repository root
and pass the output path (it reproduced the committed file exactly when it was written;
a later Kiln version may sound slightly different):

    uv run python scripts/render_pluck_sample.py docs/assets/sounds/pluck.flac
"""

import os
import sys

os.environ["KILN_AUDIO"] = "offline"

import numpy as np  # noqa: E402
import soundfile  # noqa: E402

import kiln  # noqa: E402
from kiln.sound import _shared  # noqa: E402
from kiln.sound.offline import _reset, render  # noqa: E402

_reset()
pluck = kiln.Pluck()
pluck.volume = 1.0
pluck.fx = [kiln.Reverb(size=0.6, decay=1.2, mix=0.25)]
render(0.05)
latency = _shared.limiter_latency()
pluck.note_on(kiln.note_to_freq("E4"))
audio = render(1.0 + latency / 48000)[latency:, 0].astype(np.float64)
pluck.note_off()
fade = np.ones(len(audio))
n = 4800
fade[-n:] = 0.5 + 0.5 * np.cos(np.linspace(0, np.pi, n))  # the tail fades to silence
audio = audio * fade
audio *= 0.5 / np.abs(audio).max()  # -6 dBFS peak
soundfile.write(sys.argv[1], audio.astype(np.float32), 48000, format="FLAC", subtype="PCM_16")
print(len(audio), np.abs(audio).max())
