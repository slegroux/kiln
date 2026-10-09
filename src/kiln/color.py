"""Color: an RGBA colour with HSB, hex and interpolation, after openFrameworks' ofColor."""

import numpy as np


class Color:
    """An RGBA colour with channels in 0-255. Equivalent to ofColor.

    Channels are floats and are not clamped (see ``get_clamped``). A Color can
    be passed anywhere a colour is accepted, such as ``set_color(c)`` and
    ``background(c)``, and iterates as (r, g, b, a). The named colours
    (``Color.RED`` and friends) hand out a fresh Color on every access, so
    changing one, for example ``Color.RED.set_hue(10)``, never alters the
    constant.

    Args:
        r: Red, or the gray level when ``g`` and ``b`` are omitted.
        g: Green, or the alpha when only ``r`` and ``g`` are given.
        b: Blue.
        a: Alpha.

    Attributes:
        r: Red, 0-255.
        g: Green, 0-255.
        b: Blue, 0-255.
        a: Alpha, 0-255.
    """

    __slots__ = ("a", "b", "g", "r")

    def __init__(
        self, r: float = 255.0, g: float | None = None, b: float | None = None, a: float = 255.0
    ) -> None:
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
        """Makes a Color from hue, saturation and brightness. Equivalent to ofColor::fromHsb.

        Args:
            hue: Hue, 0-255 as in oF (0 and 255 are both red; 85 is green, 170 is blue).
            saturation: Saturation, 0-255.
            brightness: Brightness, 0-255.
            a: Alpha, 0-255.

        Returns:
            The new Color.
        """
        c = cls(0.0, 0.0, 0.0, a)
        c.set_hsb(hue, saturation, brightness, a)
        return c

    @classmethod
    def from_hex(cls, hex_value: int, a: float = 255.0) -> "Color":
        """Makes a Color from a 0xRRGGBB integer. Equivalent to ofColor::fromHex.

        Args:
            hex_value: The colour as 0xRRGGBB.
            a: Alpha, 0-255.

        Returns:
            The new Color.
        """
        return cls((hex_value >> 16) & 255, (hex_value >> 8) & 255, hex_value & 255, a)

    def get_hex(self) -> int:
        """Returns the colour as a 0xRRGGBB integer, alpha dropped. Equivalent to ofColor::getHex.

        Returns:
            The channels rounded and clamped to 0-255, packed as 0xRRGGBB.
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

    def get_hue(self) -> float:
        """Returns the hue, 0-255. Equivalent to ofColor::getHue.

        Returns:
            The hue.
        """
        return self._hsb()[0]

    def get_saturation(self) -> float:
        """Returns the HSB saturation, 0-255. Equivalent to ofColor::getSaturation.

        Returns:
            The saturation.
        """
        return self._hsb()[1]

    def get_brightness(self) -> float:
        """Returns the HSB brightness, 0-255. Equivalent to ofColor::getBrightness.

        Returns:
            The brightness, the largest of r, g and b.
        """
        return max(self.r, self.g, self.b)

    def set_hsb(
        self, hue: float, saturation: float, brightness: float, a: float | None = None
    ) -> None:
        """Sets the colour from hue, saturation and brightness. Equivalent to ofColor::setHsb.

        Args:
            hue: Hue, 0-255.
            saturation: Saturation, 0-255.
            brightness: Brightness, 0-255.
            a: New alpha, or None to keep the current one.
        """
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
        if a is not None:
            self.a = float(a)

    def set_hue(self, hue: float) -> None:
        """Changes the hue, keeping saturation and brightness. Equivalent to ofColor::setHue.

        Args:
            hue: Hue, 0-255.
        """
        _, s, b = self._hsb()
        self.set_hsb(hue, s, b)

    def set_saturation(self, saturation: float) -> None:
        """Changes the saturation, keeping hue and brightness. Equivalent to ofColor::setSaturation.

        Args:
            saturation: Saturation, 0-255.
        """
        h, _, b = self._hsb()
        self.set_hsb(h, saturation, b)

    def set_brightness(self, brightness: float) -> None:
        """Changes the brightness, keeping hue and saturation. Equivalent to ofColor::setBrightness.

        Args:
            brightness: Brightness, 0-255.
        """
        h, s, _ = self._hsb()
        self.set_hsb(h, s, brightness)

    def lerp(self, other: "Color", amount: float) -> "Color":
        """Moves this colour toward ``other`` in place and returns it.

        Equivalent to ofColor::lerp, which changes the colour it is called on
        and returns ``*this``. Use ``get_lerped`` for a new Color. Alpha is
        interpolated too.

        Args:
            other: The colour at ``amount`` 1.
            amount: Position between the two, 0 to 1 (not clamped).

        Returns:
            This Color, now interpolated.
        """
        self.r += (other.r - self.r) * amount
        self.g += (other.g - self.g) * amount
        self.b += (other.b - self.b) * amount
        self.a += (other.a - self.a) * amount
        return self

    def get_lerped(self, other: "Color", amount: float) -> "Color":
        """Returns the interpolated colour as a new Color. Equivalent to ofColor::getLerped.

        Args:
            other: The colour at ``amount`` 1.
            amount: Position between the two, 0 to 1 (not clamped).

        Returns:
            A new interpolated Color; neither input changes.
        """
        return Color(
            self.r + (other.r - self.r) * amount,
            self.g + (other.g - self.g) * amount,
            self.b + (other.b - self.b) * amount,
            self.a + (other.a - self.a) * amount,
        )

    def invert(self) -> "Color":
        """Inverts r, g and b in place, leaving alpha. Equivalent to ofColor::invert.

        Returns:
            This Color.
        """
        self.r, self.g, self.b = 255.0 - self.r, 255.0 - self.g, 255.0 - self.b
        return self

    def get_inverted(self) -> "Color":
        """Returns the inverted colour as a new Color. Equivalent to ofColor::getInverted.

        Returns:
            A Color with r, g and b inverted and the same alpha.
        """
        return Color(255.0 - self.r, 255.0 - self.g, 255.0 - self.b, self.a)

    def clamp(self) -> "Color":
        """Clamps every channel to 0-255 in place. Equivalent to ofColor::clamp.

        Returns:
            This Color.
        """
        self.r, self.g, self.b, self.a = (min(max(v, 0.0), 255.0) for v in self)
        return self

    def get_clamped(self) -> "Color":
        """Returns a copy with every channel clamped to 0-255. Equivalent to ofColor::getClamped.

        Returns:
            The clamped Color.
        """
        return Color(*(min(max(v, 0.0), 255.0) for v in self))

    @staticmethod
    def limit() -> float:
        """Returns the largest channel value, 255. Equivalent to ofColor::limit.

        As in oF this is a static query, not an instance operation; the old
        in-place clamp is ``clamp``.

        Returns:
            255.0.
        """
        return 255.0

    def __iter__(self):
        yield self.r
        yield self.g
        yield self.b
        yield self.a

    def __len__(self) -> int:
        return 4

    def __getitem__(self, index: int) -> float:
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
    """Class attribute that returns a fresh Color on each access, so a constant cannot be mutated."""

    def __init__(self, rgb: tuple[int, int, int]) -> None:
        self._rgb = rgb

    def __get__(self, obj, owner=None) -> Color:
        return Color(*self._rgb)


# oF's named colours, with the exact values ofColor.cpp gives an 8-bit
# ofColor: the CSS fractions times 255, truncated (so GRAY is 127, not 128).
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
