"""A sketch whose module needs to be in sys.modules while it runs: a dataclass under
``from __future__ import annotations`` looks its module up by name."""

from __future__ import annotations

from dataclasses import dataclass

import kiln


@dataclass
class Tint:
    red: int = 200


class Tinted(kiln.App):
    def draw(self):
        kiln.background(Tint().red, 0, 0)
