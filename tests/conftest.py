"""Shared test setup."""

import os

# Test windows (hidden or visible) never take focus from the terminal or editor.
os.environ.setdefault("KILN_BACKGROUND", "1")

# Instruments never open the audio device in tests: they render offline
# (kiln.sound.offline.render). Device tests open it explicitly with SoundStream.setup.
os.environ.setdefault("KILN_AUDIO", "offline")
