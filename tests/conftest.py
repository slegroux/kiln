"""Shared test setup."""

import os

# Test windows (hidden or visible) never take focus from the terminal or editor.
os.environ.setdefault("KILN_BACKGROUND", "1")
