"""Color: an RGBA colour with HSB, hex and interpolation."""

import difflib
import re
from collections.abc import Sequence
from typing import Any, SupportsIndex, overload

import numpy as np
import numpy.typing as npt


class Color:
    """An RGBA colour with channels in 0-255.

    Channels are floats and are not clamped (see ``clamp``). A Color can
    be passed anywhere a colour is accepted, such as ``fill(c)`` and
    ``background(c)``, and iterates as (r, g, b, a). The named colours
    (``Color.RED`` and friends) hand out a fresh Color on every access, so
    changing one, for example ``Color.RED.hue = 10``, never alters the
    constant.

    ``Color("tomato")`` and ``Color("#ff6246")`` read a colour string (see ``fill``),
    with an optional alpha as the second argument.

    The named colours are ``WHITE``, ``BLACK``, ``GRAY``, ``SILVER``, ``RED``, ``GREEN``,
    ``BLUE``, ``CYAN``, ``MAGENTA``, ``YELLOW``, ``ORANGE``, ``PINK``, ``PURPLE``,
    ``GOLD``, ``BROWN``, ``IVORY``, ``NAVY``, ``MAROON``, ``OLIVE``, ``TEAL``, ``LIME``,
    ``CORAL``, ``SALMON``, ``CRIMSON``, ``INDIGO``, ``TURQUOISE``, ``SKY_BLUE``,
    ``TOMATO``, ``CHOCOLATE`` and ``FOREST_GREEN``, each a class attribute
    (``Color.TEAL``) and, in lower case, a colour string (``fill("teal")``).

    Args:
        r: Red, or the gray level when ``g`` and ``b`` are omitted, or a colour string.
        g: Green, or the alpha when only ``r`` and ``g`` are given.
        b: Blue.
        a: Alpha.

    Attributes:
        r: Red, 0-255.
        g: Green, 0-255.
        b: Blue, 0-255.
        a: Alpha, 0-255.
        hue: The hue, 0-255 (0 and 255 are red, 85 green, 170 blue); setting it keeps
            saturation and brightness.
        saturation: The HSB saturation, 0-255; setting it keeps hue and brightness.
        brightness: The HSB brightness, 0-255 (the largest of r, g and b); setting it
            keeps hue and saturation.

    See also: ``fill``, ``stroke``, ``background``.
    """

    __slots__ = ("a", "b", "g", "r")

    def __init__(
        self,
        r: float | str = 255.0,
        g: float | None = None,
        b: float | None = None,
        a: float = 255.0,
    ) -> None:
        if isinstance(r, str):
            if b is not None or a != 255.0:
                raise TypeError("Color(string) takes at most an alpha: Color(string, alpha)")
            self.r, self.g, self.b, alpha = _parse_str(r)
            self.a = float(alpha if g is None else g)
            return
        if g is None:
            self.r = self.g = self.b = float(r)
        elif b is None:
            self.r = self.g = self.b = float(r)
            a = g
        else:
            self.r, self.g, self.b = float(r), float(g), float(b)
        self.a = float(a)

    @classmethod
    def from_hsb(
        cls, hue: float, saturation: float, brightness: float, a: float = 255.0
    ) -> "Color":
        """Makes a Color from hue, saturation and brightness.

        Args:
            hue: Hue, 0-255 (0 and 255 are both red; 85 is green, 170 is blue).
            saturation: Saturation, 0-255.
            brightness: Brightness, 0-255.
            a: Alpha, 0-255.

        Returns:
            The new Color.
        """
        if cls is Color:  # skips ``__init__``'s argument checks, which these floats do not need
            c = object.__new__(Color)
            c.a = float(a)
        else:
            c = cls(0.0, 0.0, 0.0, a)
        c._set_hsb(hue, saturation, brightness)
        return c

    @classmethod
    def from_hex(cls, hex_value: "int | str", a: float | None = None) -> "Color":
        """Makes a Color from 0xRRGGBB or ``"#rrggbb[aa]"``.

        Args:
            hex_value: The colour as an integer 0xRRGGBB, or a string ``"#rrggbb"`` or
                ``"#rrggbbaa"``.
            a: Alpha, 0-255; None keeps the string's alpha (255 without one).

        Returns:
            The new Color.

        Raises:
            ValueError: The string is not ``"#rrggbb"`` or ``"#rrggbbaa"``.
        """
        if isinstance(hex_value, str):
            r, g, b, alpha = _hex(hex_value)
            return cls(r, g, b, alpha if a is None else a)
        v = hex_value
        return cls((v >> 16) & 255, (v >> 8) & 255, v & 255, 255.0 if a is None else a)

    @property
    def hex(self) -> int:
        """The colour as a 0xRRGGBB integer, alpha dropped.

        The channels are rounded and clamped to 0-255.
        """
        r, g, b = (min(max(round(v), 0), 255) for v in (self.r, self.g, self.b))
        return (r << 16) | (g << 8) | b

    def _hsb(self) -> tuple[float, float, float]:
        hi = max(self.r, self.g, self.b)
        lo = min(self.r, self.g, self.b)
        delta = hi - lo
        if hi <= 0.0:
            return 0.0, 0.0, 0.0
        sat = delta / hi * 255.0
        if delta <= 0.0:
            return 0.0, sat, hi
        if hi == self.r:
            sector = ((self.g - self.b) / delta) % 6.0
        elif hi == self.g:
            sector = (self.b - self.r) / delta + 2.0
        else:
            sector = (self.r - self.g) / delta + 4.0
        return sector / 6.0 * 255.0, sat, hi

    def _set_hsb(self, hue: float, saturation: float, brightness: float) -> None:
        s = saturation / 255.0
        h6 = (hue / 255.0 * 6.0) % 6.0
        i = int(h6)
        f = h6 - i
        p = brightness * (1.0 - s)
        q = brightness * (1.0 - s * f)
        t = brightness * (1.0 - s * (1.0 - f))
        self.r, self.g, self.b = (
            (brightness, t, p),
            (q, brightness, p),
            (p, brightness, t),
            (p, q, brightness),
            (t, p, brightness),
            (brightness, p, q),
        )[i]

    @property
    def hue(self) -> float:
        """The hue, 0-255; setting it keeps saturation and brightness."""
        return self._hsb()[0]

    @hue.setter
    def hue(self, hue: float) -> None:
        _, s, b = self._hsb()
        self._set_hsb(hue, s, b)

    @property
    def saturation(self) -> float:
        """The HSB saturation, 0-255; setting it keeps hue and brightness."""
        return self._hsb()[1]

    @saturation.setter
    def saturation(self, saturation: float) -> None:
        h, _, b = self._hsb()
        self._set_hsb(h, saturation, b)

    @property
    def brightness(self) -> float:
        """The HSB brightness, 0-255, the largest of r, g and b; setting it keeps hue and
        saturation."""
        return max(self.r, self.g, self.b)

    @brightness.setter
    def brightness(self, brightness: float) -> None:
        h, s, _ = self._hsb()
        self._set_hsb(h, s, brightness)

    def lerp(self, other: "Color", amount: float) -> "Color":
        """Returns the colour ``amount`` of the way to ``other``, as a new Color.

        Neither colour changes, like ``kiln.lerp``. Alpha is interpolated too.

        Args:
            other: The colour at ``amount`` 1.
            amount: Position between the two, 0 to 1 (not clamped).

        Returns:
            A new interpolated Color.
        """
        return Color(
            self.r + (other.r - self.r) * amount,
            self.g + (other.g - self.g) * amount,
            self.b + (other.b - self.b) * amount,
            self.a + (other.a - self.a) * amount,
        )

    def invert(self) -> "Color":
        """Returns the inverted colour as a new Color.

        Returns:
            A Color with r, g and b inverted and the same alpha; this one does not change.
        """
        return Color(255.0 - self.r, 255.0 - self.g, 255.0 - self.b, self.a)

    def clamp(self) -> "Color":
        """Returns a copy with every channel clamped to 0-255.

        Returns:
            The clamped Color; this one does not change.
        """
        return Color(*(min(max(v, 0.0), 255.0) for v in self))

    def __iter__(self):
        yield self.r
        yield self.g
        yield self.b
        yield self.a

    def __len__(self) -> int:
        return 4

    @overload
    def __getitem__(self, index: SupportsIndex) -> float: ...
    @overload
    def __getitem__(self, index: slice) -> tuple[float, ...]: ...
    def __getitem__(self, index: SupportsIndex | slice) -> float | tuple[float, ...]:
        return (self.r, self.g, self.b, self.a)[index]

    def __array__(self, dtype=None, copy=None):
        return np.array((self.r, self.g, self.b, self.a), dtype=dtype)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Color):
            return NotImplemented
        return (self.r, self.g, self.b, self.a) == (other.r, other.g, other.b, other.a)

    __hash__ = None  # type: ignore[assignment]  # mutable

    def __repr__(self) -> str:
        return f"Color({self.r:g}, {self.g:g}, {self.b:g}, {self.a:g})"


class _Named:
    """Class attribute returning a fresh Color per access, so a constant cannot be mutated."""

    def __init__(self, rgb: tuple[int, int, int]) -> None:
        self._rgb = rgb

    def __get__(self, obj, owner=None) -> Color:
        return Color(*self._rgb)


# The named colours: the CSS fractions times 255, truncated (so GRAY is 127,
# not 128).
_NAMED = {
    "WHITE": (255, 255, 255),
    "BLACK": (0, 0, 0),
    "GRAY": (127, 127, 127),
    "SILVER": (191, 191, 191),
    "RED": (255, 0, 0),
    "GREEN": (0, 255, 0),
    "BLUE": (0, 0, 255),
    "CYAN": (0, 255, 255),
    "MAGENTA": (255, 0, 255),
    "YELLOW": (255, 255, 0),
    "ORANGE": (255, 165, 0),
    "PINK": (255, 191, 202),
    "PURPLE": (128, 0, 128),
    "GOLD": (255, 214, 0),
    "BROWN": (165, 42, 42),
    "IVORY": (255, 255, 239),
    "NAVY": (0, 0, 128),
    "MAROON": (128, 0, 0),
    "OLIVE": (128, 128, 0),
    "TEAL": (0, 128, 128),
    "LIME": (0, 255, 0),
    "CORAL": (255, 126, 80),
    "SALMON": (249, 128, 114),
    "CRIMSON": (219, 20, 59),
    "INDIGO": (75, 0, 130),
    "TURQUOISE": (63, 223, 207),
    "SKY_BLUE": (135, 205, 235),
    "TOMATO": (255, 98, 70),
    "CHOCOLATE": (209, 105, 29),
    "FOREST_GREEN": (33, 138, 33),
}
for _name, _rgb in _NAMED.items():
    setattr(Color, _name, _Named(_rgb))


_LOWER = {name.lower(): rgb for name, rgb in _NAMED.items()}
_STRINGS: dict[str, tuple[float, float, float, float]] = {}


_HEX = re.compile(r"#(?:[0-9a-fA-F]{6}|[0-9a-fA-F]{8})")


def _hex(text: str) -> tuple[float, float, float, float]:
    """``"#rrggbb"`` or ``"#rrggbbaa"`` as four 0-255 floats."""
    text = text.strip()
    if _HEX.fullmatch(text):
        v = int(text[1:], 16)
        if len(text) == 7:
            v = (v << 8) | 255
        return (float(v >> 24), float((v >> 16) & 255), float((v >> 8) & 255), float(v & 255))
    short = ' (short hex "#rgb" is not supported)' if len(text) in (4, 5) else ""
    raise ValueError(f'bad hex colour {text!r}: use "#rrggbb" or "#rrggbbaa"{short}')


def _parse_str(text: str) -> tuple[float, float, float, float]:
    """A colour string, hex or a ``Color`` name (any case), as four 0-255 floats (cached)."""
    c = _STRINGS.get(text)
    if c is None:
        key = text.strip().lower()
        if key[:1] == "#":
            c = _hex(key)
        elif key in _LOWER:
            red, green, blue = _LOWER[key]
            c = (float(red), float(green), float(blue), 255.0)
        else:
            close = difflib.get_close_matches(key, _LOWER, n=1)
            hint = f"did you mean {close[0]!r}? " if close else ""
            raise ValueError(
                f'unknown colour {text!r}: {hint}give "#rrggbb", "#rrggbbaa" or a name: '
                + ", ".join(sorted(_LOWER))
            )
        text = str(text)  # a str subclass (``np.str_``) caches as a plain str
        if len(_STRINGS) < 1024:
            _STRINGS[text] = c
    return c


def to_rgba255(r: Any, g: Any = None, b: Any = None, a: Any = None) -> tuple[Any, Any, Any, Any]:
    """Any colour form ``fill`` takes, as four 0-255 numbers (not clamped).

    The numbers are the ones given: a numpy scalar or a gui ``Parameter`` stays one.

    The forms: ``(gray)``, ``(gray, alpha)``, ``(r, g, b[, a])``, ``(color[, alpha])`` where
    ``color`` is a ``Color``, an iterable (r, g, b[, a]) or a colour string (``"#rrggbb"``,
    ``"#rrggbbaa"``, or a lower-case ``Color`` name such as ``"tomato"``).

    Raises:
        TypeError: Not a colour.
        ValueError: An unknown colour string, or an iterable without 3 or 4 channels.
    """
    if b is not None:
        return (r, g, b, 255 if a is None else a)
    alpha = g if g is not None else a
    if r.__class__ is Color:  # the common case, without the generator behind ``tuple(color)``
        return (r.r, r.g, r.b, r.a) if alpha is None else (r.r, r.g, r.b, alpha)
    if r.__class__ is str or isinstance(r, str):  # ``np.str_`` too, not its characters
        c = _parse_str(r)
        return c if alpha is None else (c[0], c[1], c[2], alpha)
    if hasattr(r, "__iter__"):
        c = tuple(r)
        if len(c) == 4:
            return c if alpha is None else (c[0], c[1], c[2], alpha)
        if len(c) == 3:
            return (c[0], c[1], c[2], 255 if alpha is None else alpha)
        raise ValueError(f"a colour has 3 or 4 channels (r, g, b[, a]), got {len(c)}")
    if hasattr(r, "__float__") and not isinstance(r, bool):  # a number, a gui Parameter
        return (r, r, r, 255 if alpha is None else alpha)
    raise TypeError(
        f"not a colour: {r!r}; give a gray level, (r, g, b[, a]), a Color, "
        '"#rrggbb" or a name such as "tomato"'
    )


ColorLike = Color | str | float | Sequence[float] | npt.NDArray[np.number]
"""What a colour argument accepts: a ``Color``, a colour string, a gray level, or
(r, g, b[, a]) channels (a sequence or a numpy array)."""
