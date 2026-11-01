"""Input events: key and mouse codes, event records, the live ``kiln.mouse`` and ``kiln.keys``."""

import enum
from collections.abc import Iterator, Set
from dataclasses import dataclass, field
from typing import Final

import glfw

from kiln import _state


class Key(enum.IntEnum):
    """Codes of the non-printable keys.

    Printable keys have no member: their code is the character they
    type, so ``key == ord("a")`` and shift gives ``ord("A")``.

    See also: ``kiln.keys``, ``KeyEvent``, ``App.key_pressed``.
    """

    RETURN = 13
    ESCAPE = 27
    TAB = 9
    BACKSPACE = 8
    DELETE = 127
    SPACE = 32
    SHIFT = 0x1
    CONTROL = 0x2
    ALT = 0x4
    SUPER = 0x10
    COMMAND = 0x10
    LEFT_SHIFT = 0xE60
    RIGHT_SHIFT = 0xE61
    LEFT_CONTROL = 0xE62
    RIGHT_CONTROL = 0xE63
    LEFT_ALT = 0xE64
    RIGHT_ALT = 0xE65
    LEFT_SUPER = 0xE66
    RIGHT_SUPER = 0xE67
    LEFT_COMMAND = 0xE66
    RIGHT_COMMAND = 0xE67
    F1 = 0xE000
    F2 = 0xE001
    F3 = 0xE002
    F4 = 0xE003
    F5 = 0xE004
    F6 = 0xE005
    F7 = 0xE006
    F8 = 0xE007
    F9 = 0xE008
    F10 = 0xE009
    F11 = 0xE00A
    F12 = 0xE00B
    LEFT = 0xE00C
    UP = 0xE00D
    RIGHT = 0xE00E
    DOWN = 0xE00F
    PAGE_UP = 0xE010
    PAGE_DOWN = 0xE011
    HOME = 0xE012
    END = 0xE013
    INSERT = 0xE014


class MouseButton(enum.IntEnum):
    """Mouse buttons: ``LEFT`` 0, ``MIDDLE`` 1 and ``RIGHT`` 2.

    See also: ``kiln.mouse``, ``MouseEvent``, ``App.mouse_pressed``.
    """

    LEFT = 0
    MIDDLE = 1
    RIGHT = 2


@dataclass
class KeyEvent:
    """A key press or release.

    Attributes:
        key: The key code: a Key member, or the typed character's code.
        keycode: The GLFW key code of the physical key, independent of shift.
        scancode: The raw platform scancode.
        modifiers: The modifier keys held, as bits: ``Key.SHIFT``,
            ``Key.CONTROL``, ``Key.ALT`` and ``Key.SUPER`` (``Key.COMMAND``),
            so ``event.modifiers & kiln.Key.COMMAND`` tests for Command. Lock
            keys (Caps Lock, Num Lock) are not included.

    See also: ``Key``, ``kiln.keys``, ``App.key_pressed_event``.
    """

    key: int
    keycode: int = 0
    scancode: int = 0
    modifiers: int = 0


@dataclass
class MouseEvent:
    """A mouse event.

    Attributes:
        x: Mouse x in window points.
        y: Mouse y in window points.
        button: The button involved, or -1 for moves and scrolls.
        scroll_x: Horizontal scroll amount, 0 for other events.
        scroll_y: Vertical scroll amount, 0 for other events.
        modifiers: The modifier keys held, as bits (see ``KeyEvent.modifiers``).

    See also: ``MouseButton``, ``kiln.mouse``, ``App.mouse_pressed``.
    """

    x: float
    y: float
    button: int = -1
    scroll_x: float = 0.0
    scroll_y: float = 0.0
    modifiers: int = 0


@dataclass
class DropInfo:
    """Files dropped on the window.

    Attributes:
        files: Paths of the dropped files.
        position: Where the files were dropped, in window points.

    See also: ``kiln.testing.Drop``, ``Image``.
    """

    files: list[str] = field(default_factory=list)
    position: tuple[float, float] = (0.0, 0.0)


_SPECIAL_KEYS = {
    glfw.KEY_ENTER: Key.RETURN,
    glfw.KEY_KP_ENTER: Key.RETURN,
    glfw.KEY_ESCAPE: Key.ESCAPE,
    glfw.KEY_TAB: Key.TAB,
    glfw.KEY_BACKSPACE: Key.BACKSPACE,
    glfw.KEY_DELETE: Key.DELETE,
    glfw.KEY_LEFT_SHIFT: Key.LEFT_SHIFT,
    glfw.KEY_RIGHT_SHIFT: Key.RIGHT_SHIFT,
    glfw.KEY_LEFT_CONTROL: Key.LEFT_CONTROL,
    glfw.KEY_RIGHT_CONTROL: Key.RIGHT_CONTROL,
    glfw.KEY_LEFT_ALT: Key.LEFT_ALT,
    glfw.KEY_RIGHT_ALT: Key.RIGHT_ALT,
    glfw.KEY_LEFT_SUPER: Key.LEFT_SUPER,
    glfw.KEY_RIGHT_SUPER: Key.RIGHT_SUPER,
    glfw.KEY_LEFT: Key.LEFT,
    glfw.KEY_UP: Key.UP,
    glfw.KEY_RIGHT: Key.RIGHT,
    glfw.KEY_DOWN: Key.DOWN,
    glfw.KEY_PAGE_UP: Key.PAGE_UP,
    glfw.KEY_PAGE_DOWN: Key.PAGE_DOWN,
    glfw.KEY_HOME: Key.HOME,
    glfw.KEY_END: Key.END,
    glfw.KEY_INSERT: Key.INSERT,
    **{glfw.KEY_F1 + i: Key.F1 + i for i in range(12)},
}

_KEYPAD_CHARS = {
    **{glfw.KEY_KP_0 + i: str(i) for i in range(10)},
    glfw.KEY_KP_DECIMAL: ".",
    glfw.KEY_KP_DIVIDE: "/",
    glfw.KEY_KP_MULTIPLY: "*",
    glfw.KEY_KP_SUBTRACT: "-",
    glfw.KEY_KP_ADD: "+",
    glfw.KEY_KP_EQUAL: "=",
}

# The Key modifier bit for each GLFW modifier bit; the lock bits have none.
_GLFW_MODS = (
    (glfw.MOD_SHIFT, Key.SHIFT),
    (glfw.MOD_CONTROL, Key.CONTROL),
    (glfw.MOD_ALT, Key.ALT),
    (glfw.MOD_SUPER, Key.SUPER),
)

# The generic modifier code held while either side's key is down.
MODIFIER_KEYS: dict[int, Key] = {
    Key.LEFT_SHIFT: Key.SHIFT,
    Key.RIGHT_SHIFT: Key.SHIFT,
    Key.LEFT_CONTROL: Key.CONTROL,
    Key.RIGHT_CONTROL: Key.CONTROL,
    Key.LEFT_ALT: Key.ALT,
    Key.RIGHT_ALT: Key.ALT,
    Key.LEFT_SUPER: Key.SUPER,
    Key.RIGHT_SUPER: Key.SUPER,
}


def glfw_to_modifiers(mods: int) -> int:
    """Converts GLFW modifier bits to Kiln's (``Key.SHIFT`` | ``Key.CONTROL`` ...).

    Args:
        mods: GLFW modifier bits, lock bits included or not.

    Returns:
        The same modifiers as ``Key`` bits, without the lock keys.
    """
    out = 0
    for glfw_bit, kiln_bit in _GLFW_MODS:
        if mods & glfw_bit:
            out |= kiln_bit
    return out


# What shift types for the non-letter printable keys, on a US layout.
_US_SHIFTED = dict(zip("1234567890-=[]\\;',./`", '!@#$%^&*()_+{}|:"<>?~', strict=True))


def glfw_to_key(key: int, scancode: int, mods: int) -> int | None:
    """Maps a GLFW key press to a Kiln key code.

    Special keys map to Key members. Printable keys map to the character they
    type: letters follow shift xor caps lock, other keys use the US shift
    table. The unshifted character comes from the keyboard layout, so only the
    shifted symbols assume US.

    Args:
        key: GLFW key code.
        scancode: Platform scancode, used to ask the layout for the character.
        mods: GLFW modifier bits.

    Returns:
        The key code, or None for keys ``Key`` has no code for (caps lock, menu...).
    """
    if key in _SPECIAL_KEYS:
        return int(_SPECIAL_KEYS[key])
    if key in _KEYPAD_CHARS:
        return ord(_KEYPAD_CHARS[key])
    if not glfw.KEY_SPACE <= key <= glfw.KEY_GRAVE_ACCENT:
        return None
    if key == glfw.KEY_SPACE:
        return int(Key.SPACE)
    name = glfw.get_key_name(key, scancode)
    # One character, else the key code's ("İ" lower-cases to two characters).
    char = name.lower() if name and len(name.lower()) == 1 else chr(key).lower()
    shift = bool(mods & glfw.MOD_SHIFT)
    if char.isalpha():
        caps = bool(mods & glfw.MOD_CAPS_LOCK)
        upper = char.upper()
        # Some letters upper-case to several characters (German sharp s gives "SS").
        return ord(upper if shift != caps and len(upper) == 1 else char)
    return ord(_US_SHIFTED.get(char, char) if shift else char)


def _held_buttons() -> frozenset[int]:
    window = _state.window
    if window is None or window.gui_layer.holds_pointer:
        return frozenset()  # no sketch, or a panel has the gesture: the sketch does not
    return frozenset(window.buttons_down)


def _held_keys() -> frozenset[int]:
    window = _state.window
    if window is None:
        return frozenset()
    return frozenset(window.keys_down - window.gui_layer.keys_taken)


def _member(enum_cls, code: int) -> int:
    """``code`` as a member of ``enum_cls`` when it has one (``Key.LEFT``), else the plain code."""
    return enum_cls._value2member_map_.get(code, code)


class MouseButtons(Set):
    """The mouse buttons held now, a live set view: ``MouseButton.LEFT in kiln.mouse.buttons``.

    Empty before ``kiln.run`` and while a Gui panel holds the gesture. It is a view,
    not a value: it is not hashable, ``set(kiln.mouse.buttons)`` takes a snapshot, and
    the set operators (``&``, ``|``, ``-``) give a frozenset.
    """

    @classmethod
    def _from_iterable(cls, it) -> frozenset:
        return frozenset(it)

    def __contains__(self, button: object) -> bool:
        window = _state.window
        if window is None or window.gui_layer.holds_pointer:
            return False
        return button in window.buttons_down

    def __iter__(self) -> Iterator[int]:
        return (_member(MouseButton, b) for b in _held_buttons())

    def __len__(self) -> int:
        return len(_held_buttons())

    def __repr__(self) -> str:
        return f"<kiln.mouse.buttons {set(_held_buttons())}>"


class Mouse:
    """The mouse, live: ``kiln.mouse.x``, ``kiln.mouse.pressed``.

    Every read is the state now, so ``from kiln import mouse`` stays current.
    Before ``kiln.run`` the position reads 0 and no button is held.

    See also: ``MouseEvent``, ``MouseButton``, ``kiln.keys``.
    """

    @property
    def x(self) -> float:
        """The mouse x in window points, 0 before the window sees the mouse."""
        window = _state.window
        return window.mouse_x if window else 0.0

    @property
    def y(self) -> float:
        """The mouse y in window points, origin top-left, 0 before the window sees the mouse."""
        window = _state.window
        return window.mouse_y if window else 0.0

    @property
    def pos(self) -> tuple[float, float]:
        """The mouse position ``(x, y)`` in window points."""
        return (self.x, self.y)

    @property
    def previous_x(self) -> float:
        """The mouse x before the latest move, in window points."""
        window = _state.window
        return window.previous_mouse_x if window else 0.0

    @property
    def previous_y(self) -> float:
        """The mouse y before the latest move, in window points."""
        window = _state.window
        return window.previous_mouse_y if window else 0.0

    @property
    def pressed(self) -> bool:
        """True while any button is held and no Gui panel holds the gesture."""
        return bool(_held_buttons())

    @property
    def buttons(self) -> MouseButtons:
        """The buttons held: ``MouseButton.LEFT in kiln.mouse.buttons``."""
        return _BUTTONS

    def __repr__(self) -> str:
        return f"<kiln.mouse x={self.x} y={self.y} pressed={self.pressed}>"


class Keys(Set):
    """The keys held now, a live set view: ``Key.LEFT in kiln.keys``, ``ord("a") in kiln.keys``.

    It holds Key members and character codes, leaving out
    keys a Gui text field or an open popup took. Empty before ``kiln.run``. It is a view,
    not a value: it is not hashable, ``set(kiln.keys)`` takes a snapshot, and the set
    operators (``&``, ``|``, ``-``) give a frozenset.

    See also: ``Key``, ``KeyEvent``, ``kiln.mouse``.
    """

    @classmethod
    def _from_iterable(cls, it) -> frozenset:
        return frozenset(it)

    def __contains__(self, key: object) -> bool:
        window = _state.window
        if window is None:
            return False
        return key in window.keys_down and key not in window.gui_layer.keys_taken

    def __iter__(self) -> Iterator[int]:
        return (_member(Key, k) for k in _held_keys())

    def __len__(self) -> int:
        return len(_held_keys())

    @property
    def pressed(self) -> bool:
        """True while any key is held."""
        return bool(_held_keys())

    def __repr__(self) -> str:
        return f"<kiln.keys {set(_held_keys())}>"


_BUTTONS = MouseButtons()
mouse: Final[Mouse] = Mouse()
"""The mouse, a ``Mouse``: ``kiln.mouse.x``, ``kiln.mouse.pressed``."""
keys: Final[Keys] = Keys()
"""The keys held now, a ``Keys`` view: ``Key.LEFT in kiln.keys``."""
