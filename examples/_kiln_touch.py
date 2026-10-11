"""The Kiln touch: the palette, heat ramp and caption shared by the remix_*.py sketches.

Every remix reads its source through the kiln: fire, clay, glaze, glass and ash. Energy
shows as incandescence on a pyrometric ramp (dull red, cherry, orange, yellow, white
heat), frames fade instead of clearing, and glazes give the cool colours.
"""

import numpy as np

import kiln

# Grounds and accents, 0-255 RGB.
CLAY = (20, 13, 11)  # the dark ground most pieces start from
ASH = (232, 226, 214)
EMBER = (217, 67, 43)  # Kiln's brand colour

# Traditional glazes, each a ramp from its thin (pooled light) to thick (deep) colour.
GLAZES = {
    "celadon": [(214, 228, 208), (143, 185, 168), (74, 120, 108)],
    "cobalt": [(178, 196, 232), (47, 93, 156), (16, 34, 82)],
    "tenmoku": [(196, 120, 52), (92, 44, 22), (24, 12, 8)],
    "shino": [(246, 238, 226), (226, 186, 158), (186, 112, 82)],
    "copper_red": [(240, 150, 140), (168, 32, 38), (82, 10, 18)],
    "turquoise": [(196, 236, 228), (52, 170, 170), (14, 82, 96)],
    "gold": [(255, 236, 170), (212, 162, 72), (120, 82, 30)],
}

# Pyrometric colours: what clay looks like as it heats, from cold to white heat.
_HEAT_STOPS = np.array(
    [
        (0.00, 28, 10, 8),
        (0.18, 110, 18, 10),  # dull red, ~600 °C
        (0.38, 196, 40, 16),  # cherry, ~800 °C
        (0.58, 240, 104, 24),  # orange, ~1000 °C
        (0.78, 255, 186, 72),  # yellow, ~1150 °C
        (1.00, 255, 246, 226),  # white heat, ~1300 °C
    ]
)


def _ramp(stops: np.ndarray, t) -> np.ndarray:
    """Interpolates (position, r, g, b) stops at ``t`` (clipped to 0-1); returns (n, 3)."""
    t = np.clip(np.asarray(t, dtype=float).reshape(-1), 0.0, 1.0)
    return np.stack([np.interp(t, stops[:, 0], stops[:, c]) for c in (1, 2, 3)], axis=1)


def heat(t) -> np.ndarray:
    """Returns the incandescent colour of each temperature in ``t`` (0 cold, 1 white heat).

    Args:
        t: A number or array of numbers; values outside 0-1 are clipped.

    Returns:
        An (n, 3) float array of 0-255 RGB, ready for the bulk draws' ``color``.
    """
    return _ramp(_HEAT_STOPS, t)


def glaze(name: str, t) -> np.ndarray:
    """Returns a glaze's colour from thin (``t`` = 0) to thick (``t`` = 1), as (n, 3) RGB.

    Args:
        name: A key of ``GLAZES``.
        t: A number or array of numbers; values outside 0-1 are clipped.
    """
    rgb = np.array(GLAZES[name], dtype=float)
    stops = np.column_stack([np.linspace(0, 1, len(rgb)), rgb])
    return _ramp(stops, t)


def with_alpha(rgb: np.ndarray, alpha) -> np.ndarray:
    """Appends an alpha channel (a number or an (n,) array, 0-255) to (n, 3) colours."""
    rgb = np.asarray(rgb, dtype=float)
    a = np.broadcast_to(np.asarray(alpha, dtype=float), (len(rgb),))
    return np.column_stack([rgb, a])


def fade(width: float, height: float, amount: float, ground=CLAY) -> None:
    """Dims everything drawn so far toward ``ground`` by ``amount`` (0-255 alpha).

    Draw it first in a frame (with automatic background clearing off, or inside an
    Fbo) to leave an afterglow instead of clearing.
    """
    kiln.push_style()
    kiln.enable_alpha_blending()
    kiln.fill()
    kiln.set_color(*ground, amount)
    kiln.draw_rectangle(0, 0, width, height)
    kiln.pop_style()


def caption(title: str, line: str, credit: str, x: float = 24, y: float | None = None) -> None:
    """Draws the small caption every remix carries: title, one line, then its credit."""
    y = kiln.get_height() - 52 if y is None else y
    kiln.push_style()
    kiln.enable_alpha_blending()
    kiln.set_color(*ASH, 230)
    kiln.draw_bitmap_string(title.upper(), x, y, 2)
    kiln.set_color(*ASH, 170)
    kiln.draw_bitmap_string(line, x, y + 18)
    kiln.set_color(*EMBER, 200)
    kiln.draw_bitmap_string(credit, x, y + 32)
    kiln.pop_style()
