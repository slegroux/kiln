"""Gui: a control panel that Kiln draws on top of the sketch and feeds with input first."""

import json
import numbers
import os
import tempfile
import warnings
from collections.abc import Callable, Iterable, Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path

from kiln import _state
from kiln.color import Color
from kiln.events import Key, MouseButton
from kiln.graphics import circle, fill, rect
from kiln.gui import theme
from kiln.gui.parameter import GridParameter, Parameter, choice_kind
from kiln.gui.widgets import (
    Button,
    ColorPicker,
    Dropdown,
    Folder,
    Fonts,
    Graph,
    Keyboard,
    Knobs,
    Label,
    Meter,
    Pads,
    RangeSlider,
    Scope,
    Segmented,
    Slider,
    Spectrum,
    StepGrid,
    TextField,
    Toggle,
    Widget,
    XYPad,
    _bounds,
    chevron,
    ease,
    lerp,
    note_number,
    outline,
    rounded,
    shadow,
)


def _read_umask() -> int:
    """The process umask, read once at import: reading it sets it, for a moment."""
    umask = os.umask(0)
    os.umask(umask)
    return umask


# The mode a new file gets. Read here, not at each write: os.umask(0) is process-wide, so a
# file another thread creates between the two calls would be made world-writable.
_NEW_FILE_MODE = 0o666 & ~_read_umask()


def _write_atomic(path: Path, text: str) -> None:
    """Writes ``text`` to ``path`` whole or not at all.

    The text goes to a uniquely named temporary file in the same folder, which then
    replaces ``path``, so a crash never leaves half a file, a file that happens to have a
    temporary name is never overwritten, and two saves at once don't share a temporary file.
    The temporary file is removed if anything fails.
    """
    fd, temp = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".tmp")
    try:
        try:
            mode = path.stat().st_mode & 0o7777
        except OSError:
            mode = _NEW_FILE_MODE
        with os.fdopen(fd, "w") as f:
            f.write(text)
        os.chmod(temp, mode)
        os.replace(temp, path)
    except BaseException:
        Path(temp).unlink(missing_ok=True)
        raise


class Gui:
    """A panel of controls drawn by Kiln on top of the sketch.

    Make it in ``setup`` and add controls; each control returns the ``Parameter`` it edits,
    so the sketch reads it like a number (``param.value`` sets it)::

        def setup(self):
            self.gui = kiln.Gui("Circle")
            self.radius = self.gui.slider("radius", 80.0, 10.0, 200.0)

        def draw(self):
            kiln.circle(320, 240, self.radius)

    **The controls.**

    | Call | Returns | Read it as |
    |---|---|---|
    | ``slider(name, value, min, max)`` | a number Parameter (int or float) | ``radius * 2`` |
    | ``toggle(name, value=False)`` | a bool Parameter | ``if halo:`` |
    | ``button(name, on_click)`` | nothing; calls ``on_click()`` | |
    | ``label(name, value="")`` | a text Parameter | set ``.value`` to show something |
    | ``color(name, value)`` | a Parameter holding a ``Color`` | ``kiln.fill(ink)`` |
    | ``xy(name, value, min, max)`` | a Parameter holding ``(x, y)`` | ``x, y = pad`` |
    | ``range(name, value, min, max)`` | a Parameter holding ``(low, high)`` | ``lo, hi = span`` |
    | ``knobs((name, value, min, max), ...)`` | one number Parameter per knob | a number |
    | ``steps(name, tracks, steps=16)`` | a grid Parameter: rows of 0, 1 or 2 | ``grid.patterns`` |
    | ``choice(name, options, value=None)`` | a Parameter holding the chosen str | ``shape == s`` |
    | ``text(name, value="")`` | a text Parameter | ``str(caption)`` |
    | ``graph(name, fn, min, max)``, ``meter(name, fn)`` | nothing; read ``fn()`` every frame | |
    | ``spectrum(name, fn)``, ``scope(name, fn)`` | nothing; read an array from ``fn()`` | |
    | ``keyboard(name, low, octaves)``, ``pads(name, rows, cols)`` | nothing; call ``on_note`` | |
    | ``with folder(name):`` | nothing; groups the controls made inside | |

    Anything that holds a tuple or a colour is used as a plain value: unpack it, or pass
    it to a drawing call. Wherever a real ``str``, ``tuple`` or ``Color`` is needed (a
    dictionary key, say), take its ``.value``.

    There is no ``draw`` call: every panel is drawn after ``App.draw``, on top,
    on the window (even if an Fbo was left open), with its own transform and
    style, which are put back afterwards. The panels are drawn on a copy of the
    frame, never into the sketch's canvas, so a sketch that keeps its frames
    (``window.auto_clear = False``, trails) keeps its art under them. A sketch
    with no Gui is unaffected.

    The panels are a tool, not part of the art: ``save_screen``,
    ``Image.grab_screen`` and ``kiln.testing.render_frames`` return the sketch
    without them (``render_frames(..., with_gui=True)`` keeps them, for docs).

    Input reaches the panels before the sketch. A press on a visible panel is
    theirs, along with the drags and the release that follow it, so
    ``mouse_pressed``, ``mouse_dragged`` and ``mouse_released`` never see it;
    a press elsewhere goes to the sketch as usual. A scroll over a panel is the
    panel's too (the control under the pointer may use it). Mouse moves always
    reach ``mouse_moved``. A click raises the panel above the others. Tab on
    its own shows or hides every panel, and still reaches ``key_pressed``.
    Polling agrees: ``kiln.mouse.pressed`` is False while a panel holds the pointer, and
    ``kiln.keys`` leaves out keys a focused text field or an open popup took.

    **Using the panel.** Nearly everything is by mouse.

    | Do this | To get this |
    |---|---|
    | Click a slider | The value jumps there. |
    | Drag a slider | The value follows the mouse. |
    | Hold Shift while dragging | Fine control: the value moves a tenth as far. |
    | Double-click a slider | It resets to its default. |
    | Click a toggle | It flips. |
    | Click or drag an XY pad, a range, a knob | It moves; Shift for a tenth, double-click resets. |
    | Click a choice or a colour row | Picks that option, or opens the list or the picker. |
    | Click a text field | You type; Return, Esc or Tab finishes. |
    | Click a button | It does its thing (on release, with the pointer still on it). |
    | Click a folder's caption | Folds the controls under it, and back. |
    | Rest on a control | Its tip appears, if it has one. |
    | Drag the header | Moves the panel (it stays inside the window, even after a resize). |
    | Click the chevron | Folds the panel to its header, and back. |
    | Press Tab | Hides every panel, or shows them all again. |

    **From code.**

    | Name | What it does |
    |---|---|
    | ``visible`` | Whether the panel is drawn and takes the mouse. Tab flips it on every panel. |
    | ``collapsed`` | True shows only the header. The chevron flips it. |
    | ``remove()`` | Takes the panel away for good. Its Parameters keep working. |
    | ``x``, ``y``, ``width`` | Where it is. Dragging the header changes ``x`` and ``y``. |

    **What a panel costs.** A panel with forty controls of every kind adds two draw
    calls: one for every shape, one for every string. The CPU it adds to a frame is
    mostly the copy of the frame that the panel is drawn on, which grows with the
    window's pixels:

    | Window | Panel's cost per frame |
    |---|---|
    | 1280 x 800 px | about 0.07 to 0.11 ms |
    | 2560 x 1600 px | about 0.3 to 1.9 ms |
    | full screen, 3456 x 2234 px (a Retina laptop) | about 2 to 3 ms |

    A hidden panel (Tab, or ``visible = False``) costs nothing: it is not drawn, and the
    functions of its ``graph``, ``meter``, ``spectrum`` and ``scope`` rows are not called.
    While it is shown, those rows call ``fn()`` once per frame, so keep it cheap.

    Each control's Parameter has a ``path``, its folders' names and its own
    joined by ``/`` (``"Flow/speed"``). Paths are unique in a panel: making a
    control whose path is taken raises ValueError, so the same name may appear
    in different folders but not twice in one.

    Hovering a control shows a pointing hand (clickable), a horizontal-resize arrow
    (slider), a vertical-resize arrow (knob) or a crosshair (XY pad), and after about
    0.6 s its ``tip`` if it has one. The cursor changes only when the pointer enters or
    leaves a control, so a sketch that sets its own cursor is not fought every frame.

    Args:
        title: The header's text.
        x: The panel's left edge, in window points.
        y: The panel's top edge, in window points.
        width: The panel's width, in points.

    Raises:
        RuntimeError: No sketch is running: make panels in ``setup`` (or later).

    Attributes:
        title: The header's text.
        x: The panel's left edge, in window points. Dragging the header changes it.
        y: The panel's top edge, in window points.
        width: The panel's width, in points.
        collapsed: Whether only the header shows. The chevron toggles it.
        visible: Whether the panel is drawn and takes the mouse. Tab toggles it.

    See also: ``Parameter``, ``SynthPanel``, ``kiln.mouse``.
    """

    title: str = "Controls"
    x: float = 16.0
    y: float = 16.0
    width: float = 260.0

    def __init__(
        self, title: str = "Controls", x: float = 16, y: float = 16, width: float = 260
    ) -> None:
        if _state.window is None:
            raise RuntimeError(
                "kiln.Gui needs a running App: make it in App.setup, inside kiln.run() "
                "or kiln.testing.render_frames()."
            )
        self.title = title
        self.x = float(x)
        self.y = float(y)
        self.width = float(width)
        self._visible = True
        self._collapsed = False
        self.accent = theme.ACCENT
        self._rows: list[Widget] = []
        self._params: dict[str, Parameter] = {}  # every control's Parameters, by path
        self._folders: list[Folder] = []  # the folders open around the control being added
        self._grab: tuple[float, float] | None = None  # pointer offset while the header is dragged
        self._active: Widget | None = None  # the control pressed, until the release
        self._chevron = 0.0  # eased hover of the chevron
        self._layer = _state.window.gui_layer
        self._layer.add(self)

    @property
    def collapsed(self) -> bool:
        """Whether only the header shows. The chevron toggles it.

        Collapsing a panel from code ends its drag, drops the focus from a field
        in it and closes its popup, as hiding does.
        """
        return self._collapsed

    @collapsed.setter
    def collapsed(self, value: bool) -> None:
        self._collapsed = bool(value)
        if self._collapsed:
            self._layer.release_panel(self)

    @property
    def visible(self) -> bool:
        """Whether the panel is drawn and takes input.

        Tab toggles it on every panel. Hiding a panel mid-drag ends the drag.
        """
        return self._visible

    @visible.setter
    def visible(self, value: bool) -> None:
        self._visible = bool(value)
        if not self._visible:
            self._layer.release_panel(self)

    def remove(self) -> None:
        """Takes the panel off the window: it is no longer drawn and takes no input.

        Its Parameters keep working. Removing it again does nothing.
        """
        self._layer.remove(self)

    @property
    def accent(self) -> tuple[float, float, float]:
        """The accent colour, (r, g, b) in 0-255.

        Set it to a ``kiln.Color`` or any (r, g, b[, a]) of 0-255 channels; alpha
        is ignored. Ember orange (#FF7A45) by default.
        """
        return self._accent

    @accent.setter
    def accent(self, color: Iterable[float]) -> None:
        r, g, b, *_ = color
        self._accent = (float(r), float(g), float(b))

    def slider(
        self,
        name: str,
        value: float,
        min: float,
        max: float,
        *,
        format: str | None = None,
        tip: str | None = None,
    ) -> Parameter:
        """Adds a slider row and returns its Parameter.

        The slider is an int slider when ``value``, ``min`` and ``max`` are all
        ints (it only ever yields ints), and a float slider otherwise.

        The value shown on the row is automatic: an int slider shows whole
        numbers with thousands separators, and a float slider shows about three
        significant digits of its range (0 to 5 shows ``1.60``, 10 to 300 shows
        ``140.0``). Pass ``format`` to choose the text yourself.

        Args:
            name: The name shown on the row.
            value: The starting value, also the default a double-click restores.
            min: The value at the left end.
            max: The value at the right end.
            format: A ``str.format`` pattern for the displayed value, such as
                ``'{:.2f}'``, ``'{:.0%}'`` or ``'{:,} px'``. It applies to int
                and float sliders alike. None (the default) is the automatic rule.
            tip: A tooltip shown after about 0.6 s of hover.

        Returns:
            The Parameter the slider edits.

        Raises:
            ValueError: ``min`` is not less than ``max``, ``value`` is outside them,
                ``format`` is not a ``str.format`` pattern for one number, or the
                panel already has a control at this path.
            TypeError: A bound or the value is not a number, or ``format`` is not a str.
        """
        param = Parameter(name, value, min, max)
        self._check_span("slider", name, param, min, max)
        self._check_format("slider", name, format, (param.value, param.min, param.max))
        self._add(Slider(param, format, tip))
        return param

    def toggle(self, name: str, value: bool = False, *, tip: str | None = None) -> Parameter:
        """Adds a pill switch and returns its Parameter.

        A click flips it, and its knob eases across over about 0.12 s. The
        Parameter is a bool: ``bool(param)`` or ``if param:`` reads it, and
        ``param.value = True`` sets it.

        Args:
            name: The name shown on the row.
            value: The starting state, which a ``reset`` restores.
            tip: A tooltip shown after about 0.6 s of hover.

        Returns:
            The Parameter the toggle edits.
        """
        param = Parameter(name, bool(value))
        self._add(Toggle(param, tip))
        return param

    def button(self, name: str, on_click: Callable[[], None], *, tip: str | None = None) -> None:
        """Adds a button that calls ``on_click()`` once per click.

        The click counts on release, when the pointer is still on the button;
        releasing elsewhere cancels it. The button shows in the accent colour
        while it is pressed.

        Args:
            name: The text on the button.
            on_click: Called with no arguments.
            tip: A tooltip shown after about 0.6 s of hover.
        """
        self._add(Button(name, on_click, tip))

    def label(self, name: str, value: str = "", *, tip: str | None = None) -> Parameter:
        """Adds a read-only row, a name and a value, and returns its Parameter.

        Set ``param.value`` from the sketch (every frame is fine) to change the
        text; anything you set is shown as text, so a number works. Clicks on it
        do nothing.

        Args:
            name: The name shown on the left.
            value: The starting text, shown on the right.
            tip: A tooltip shown after about 0.6 s of hover.

        Returns:
            The Parameter holding the text.
        """
        param = Parameter(name, str(value))
        self._add(Label(param, tip))
        return param

    def color(
        self, name: str, value: "Color | Iterable[float]", *, tip: str | None = None
    ) -> Parameter:
        """Adds a colour picker and returns its Parameter.

        The row shows the colour as a swatch and ``#RRGGBB``. Clicking it opens
        an HSV square, a hue bar and an alpha bar under it; clicking again
        closes them. The Parameter holds a ``kiln.Color``, so it goes straight into
        ``fill(param)`` and ``background(param)``. Assign a colour
        (``param.value = kiln.Color(...)`` or a tuple of 0-255 channels) to change
        it; the picker follows. Don't change the Color in place: the Parameter
        will not notice.

        Args:
            name: The name shown on the row.
            value: The starting colour, a ``kiln.Color`` or (r, g, b[, a]) of
                0-255 channels, also the default ``reset`` restores.
            tip: A tooltip shown after about 0.6 s of hover.

        Returns:
            The Parameter the picker edits.

        Raises:
            TypeError: ``value`` is not a colour.
            ValueError: ``value`` has other than 3 or 4 channels, or the panel
                already has a control at this path.
        """
        param = Parameter(name, value, kind="color")
        self._add(ColorPicker(param, tip))
        return param

    def xy(
        self,
        name: str,
        value: tuple[float, float] = (0.0, 0.0),
        min: float = -1.0,
        max: float = 1.0,
        *,
        tip: str | None = None,
    ) -> Parameter:
        """Adds an XY pad and returns its Parameter.

        A square pad with a handle and a crosshair. Click to jump, drag to move,
        hold Shift to drag a tenth as far, double-click to reset. The pad's top
        left is (min, min) and its bottom right (max, max), so ``y`` grows
        downward like window coordinates. The Parameter holds an (x, y) tuple of
        floats, both clamped to [min, max]: ``x, y = pad`` unpacks it and
        ``pad.value = (0.5, -0.5)`` sets it.

        Args:
            name: The name shown beside the pad.
            value: The starting (x, y), also the default a double-click restores.
            min: The smallest x and y.
            max: The largest x and y.
            tip: A tooltip shown after about 0.6 s of hover.

        Returns:
            The Parameter the pad edits.

        Raises:
            ValueError: ``min`` is not less than ``max``, ``value`` is outside them,
                or the panel already has a control at this path.
            TypeError: ``value`` is not a pair of numbers.
        """
        param = Parameter(name, value, min, max, kind="xy")
        self._check_span("xy", name, param, min, max)
        self._add(XYPad(param, tip))
        return param

    def range(
        self,
        name: str,
        value: tuple[float, float],
        min: float,
        max: float,
        *,
        format: str | None = None,
        tip: str | None = None,
    ) -> Parameter:
        """Adds a range slider, two handles on one track, and returns its Parameter.

        A press grabs the nearer handle, the handles never cross, Shift drags a
        tenth as far and a double-click resets both. The Parameter holds a
        (low, high) tuple of floats: ``lo, hi = cut`` unpacks it. Setting it with
        the low end above the high one raises ValueError.

        Args:
            name: The name shown on the left.
            value: The starting (low, high), also the default a double-click restores.
            min: The value at the left end.
            max: The value at the right end.
            format: A ``str.format`` pattern for each end of the shown "low to high",
                such as ``'{:.0f}Hz'``. None shows about three significant digits.
            tip: A tooltip shown after about 0.6 s of hover.

        Returns:
            The Parameter the slider edits.

        Raises:
            ValueError: ``min`` is not less than ``max``, ``value`` is outside them
                or has its low end above its high end, ``format`` is not a
                ``str.format`` pattern for one number, or the panel already has a
                control at this path.
            TypeError: ``value`` is not a pair of numbers.
        """
        param = Parameter(name, value, min, max, kind="range")
        self._check_span("range", name, param, min, max)
        self._check_format("range", name, format, (*param.value, param.min, param.max))
        self._add(RangeSlider(param, format, tip))
        return param

    def knobs(
        self, *knobs: tuple[str, float, float, float], tip: str | None = None
    ) -> list[Parameter]:
        """Adds a row of rotary knobs and returns their Parameters, one per knob.

        Each knob is a ``(name, value, min, max)`` tuple. Each knob sweeps an arc with a pointer
        and its name below. Drag vertically: 150 points up moves a knob across its whole
        range, Shift drags a tenth as far, a double-click resets that knob, and the
        scroll wheel over a knob nudges it. While a knob is held its name shows its
        value. As for ``slider``, a knob whose value, min and max are all ints only
        yields ints.

        Args:
            *knobs: One ``(name, value, min, max)`` tuple per knob, left to right.
            tip: A tooltip for the row, shown after about 0.6 s of hover.

        Returns:
            The Parameters the knobs edit, in order.

        Raises:
            ValueError: No knobs, a ``min`` that is not less than its ``max``, a value
                outside them, or a name already used at this path in the panel.
            TypeError: A knob is not a ``(name, value, min, max)`` tuple, or has a
                value that is not a number.
        """
        if not knobs:
            raise ValueError("knobs() needs at least one (name, value, min, max)")
        params = []
        for knob in knobs:
            if not isinstance(knob, tuple) or len(knob) != 4:
                raise TypeError(f"each knob is a (name, value, min, max) tuple, got {knob!r}")
            name, value, low, high = knob
            param = Parameter(name, value, low, high)
            self._check_span("knob", name, param, low, high)
            params.append(param)
        self._add(Knobs(params, tip))
        return params

    def steps(
        self,
        name: str,
        tracks: Iterable[str],
        steps: int = 16,
        value: Iterable[Iterable[int]] | None = None,
        *,
        tip: str | None = None,
    ) -> GridParameter:
        """Adds a step grid and returns its Parameter.

        A row per track with its name on the left and a cell per step: off, a hit or an
        accent. Click a cell to toggle it between off and hit (an accent goes off),
        Shift-click to make it an accent, and drag to paint the value the press set over
        the cells you cross, along a row or across rows. A double-click on a track's name
        clears its row. A bar line marks every four steps.

        The Parameter holds a tuple of rows, each a tuple of ``steps`` ints: 0 off, 1 hit,
        2 accent. It has ``tracks``; ``patterns[track]``, which reads or sets a row in the
        sequencer's string form (``x`` hit, ``X`` accent, ``.`` rest, one character a
        step); and a ``playhead`` that lights a column: set it each frame from your
        sequencer (``grid.playhead = step``), or None for none.

        Args:
            name: The name of the Parameter (the grid shows only its tracks).
            tracks: The row names, top to bottom, each different.
            steps: Cells per row.
            value: The starting rows (all off when None), also what ``reset`` restores.
            tip: A tooltip for the grid, shown after about 0.6 s of hover.

        Returns:
            The Parameter the grid edits.

        Raises:
            ValueError: No tracks, repeated track names, ``steps`` below 1 or too many to
                fit the panel (a cell under 1 pt wide), ``value`` of the wrong shape or
                with a cell that is not 0, 1 or 2, or a name already used at this path in
                the panel.
            TypeError: ``tracks`` holds something that is not a string, or ``steps`` is
                not an int.
        """
        tracks = tuple(tracks)
        if not tracks or not all(isinstance(t, str) for t in tracks):
            raise TypeError(f"steps {name!r}: tracks are one or more strings, got {tracks!r}")
        if len(set(tracks)) != len(tracks):
            raise ValueError(f"steps {name!r}: track names must be different, got {tracks!r}")
        if not isinstance(steps, numbers.Integral) or isinstance(steps, bool):
            raise TypeError(f"steps {name!r}: steps must be an int, got {steps!r}")
        steps = int(steps)
        if steps < 1:
            raise ValueError(f"steps {name!r}: steps must be at least 1, got {steps}")
        # A cell is the row's width over the steps, less 2 pt of gap: keep it positive.
        if (self.width - 2 * theme.PAD - theme.STEPS_LABEL_W - theme.GRAPH_INSET) / steps < 3:
            raise ValueError(
                f"steps {name!r}: {steps} steps do not fit a panel {self.width:g} wide, "
                "use fewer steps or a wider Gui"
            )
        param = GridParameter(name, tracks, steps, value)
        self._add(StepGrid(param, tip))
        return param

    def choice(
        self, name: str, options: Iterable[str], value: str | None = None, *, tip: str | None = None
    ) -> Parameter:
        """Adds a choice of one option among several and returns its Parameter.

        The row picks its own form. Up to four options that each fit their
        share of the row show whole, as a segmented control: click one to choose
        it, and the highlight slides over. More options, or longer ones, make a
        dropdown: the box shows the chosen option, and a click opens the list
        of all of them above every panel, where a click chooses one. A click
        anywhere else, or Esc, closes the list and changes nothing.

        The Parameter's value is the chosen option itself, a str: compare it
        (``if shape == "dots":``) or set it (``shape.value = "rings"``) to
        another option. Setting anything that is not an option raises ValueError.
        A Parameter is not a str and hashes by its object, so to key a dict by the choice
        use ``.value`` (or ``str(p)``): ``PALETTES[palette.value]``.

        Args:
            name: The name shown on the row.
            options: The options, as distinct strings, in the order shown.
            value: The option chosen at the start, also the one ``reset``
                restores; None (the default) is the first.
            tip: A tooltip shown after about 0.6 s of hover.

        Returns:
            The Parameter holding the chosen option.

        Raises:
            ValueError: ``options`` is empty or has a duplicate, ``value`` is not
                one of them, or the panel already has a control at this path.
            TypeError: ``options`` is a bare str, or an option is not a str.
        """
        if isinstance(options, str):
            raise TypeError(f"choice {name!r}: options must be a sequence of str, got {options!r}")
        options = tuple(options)
        if not options:
            raise ValueError(f"choice {name!r}: needs at least one option")
        for option in options:
            if not isinstance(option, str):
                raise TypeError(f"choice {name!r}: options must be str, got {option!r}")
        if len(set(options)) != len(options):
            raise ValueError(f"choice {name!r}: options must be distinct, got {options!r}")
        start = options[0] if value is None else value
        param = Parameter(name, start, kind=choice_kind(options))
        fonts = self._layer.fonts  # loaded when this panel registered with the layer
        if fonts is not None and Segmented.fits(name, options, fonts, self.width - 2 * theme.PAD):
            self._add(Segmented(param, options, tip))
        else:
            self._add(Dropdown(param, options, tip))
        return param

    def text(self, name: str, value: str = "", *, tip: str | None = None) -> Parameter:
        """Adds a one-line text field and returns its Parameter, a str.

        Click the field to type: the caret goes to the nearest character and
        blinks. Printable ASCII types at the caret, Backspace and Delete delete,
        Left, Right, Home and End move the caret, and a held key repeats. The
        Parameter changes as you type. Return, Esc, Tab or a click anywhere else
        ends the editing.

        While the field is being edited it takes every key: none reaches the
        sketch's key handlers, Esc does not quit and Tab does not hide the panels.
        A key's release goes where its press went.

        Args:
            name: The name shown on the row.
            value: The starting text, which a ``reset`` restores.
            tip: A tooltip shown after about 0.6 s of hover.

        Returns:
            The Parameter holding the text.
        """
        param = Parameter(name, str(value))
        self._add(TextField(param, tip))
        return param

    @contextmanager
    def folder(
        self, name: str, collapsed: bool = False, *, tip: str | None = None
    ) -> Iterator[None]:
        """Groups the controls made inside a ``with`` block under a foldable caption.

        Clicking the caption folds the group, and the panel's height follows.
        Folders nest::

            with self.gui.folder("Flow"):
                self.scale = self.gui.slider("scale", 0.5, 0.0, 1.0)

        Args:
            name: The caption, shown in capitals.
            collapsed: Whether the group starts folded.
            tip: A tooltip shown after about 0.6 s of hover on the caption.
        """
        self._add(Folder(name, collapsed, tip), push=True)
        try:
            yield
        finally:
            self._folders.pop()

    def graph(
        self,
        name: str,
        fn: Callable[[], float],
        min: float,
        max: float,
        *,
        tip: str | None = None,
    ) -> None:
        """Adds a live graph: a line of ``fn()`` over the last two seconds or so.

        The panel calls ``fn()`` once per frame it draws, keeps the last
        ``theme.GRAPH_HISTORY`` values (two seconds at 60 fps) and draws them as
        one line from ``min`` (the bottom) to ``max`` (the top); a value outside
        them is clamped on the graph. The row also shows the current value as
        text. It is read-only: it takes no input, and a click on it never
        reaches the sketch.

        Args:
            name: The name shown on the row.
            fn: Called with no arguments, returns a number.
            min: The value at the graph's bottom.
            max: The value at its top.
            tip: A tooltip shown after about 0.6 s of hover.

        Raises:
            ValueError: ``min`` is not less than ``max``.
            TypeError: ``fn`` is not callable, or a bound is not a number.
        """
        if not callable(fn):
            raise TypeError(f"graph {name!r}: fn must be callable, got {fn!r}")
        try:
            ok = min < max
        except TypeError:
            raise TypeError(f"graph {name!r}: min and max must be numbers") from None
        if not ok:
            raise ValueError(f"graph {name!r}: min {min} must be less than max {max}")
        self._add(Graph(name, fn, float(min), float(max), tip))

    def meter(self, name: str, fn: Callable[[], float], *, tip: str | None = None) -> None:
        """Adds a level meter: a row of segments lit up to ``fn()``, a number in [0, 1].

        The panel calls ``fn()`` once per frame it draws; a value outside [0, 1]
        is clamped. A thin marker holds the highest recent level for about
        ``theme.METER_HOLD`` seconds, then falls back, timed by the frame clock.
        Read-only, like ``graph``.

        Args:
            name: The name shown on the row.
            fn: Called with no arguments, returns a number in [0, 1].
            tip: A tooltip shown after about 0.6 s of hover.

        Raises:
            TypeError: ``fn`` is not callable.
        """
        if not callable(fn):
            raise TypeError(f"meter {name!r}: fn must be callable, got {fn!r}")
        self._add(Meter(name, fn, tip))

    def spectrum(
        self,
        name: str,
        fn: Callable[[], Sequence[float]],
        *,
        bands: int | None = None,
        log: bool = True,
        tip: str | None = None,
    ) -> None:
        """Adds a spectrum: one bar per band of ``fn()``, with peak caps that hold, then fall.

        The panel calls ``fn()`` once per frame it draws. It returns
        magnitudes in [0, 1], one per frequency band from low to high (a list
        or a numpy array); a value outside is clamped and NaN or infinity reads
        as 0. With sound, pass ``lambda: kiln.master.spectrum(64)``.

        The bars are as many as ``bands``, or as many as ``fn()`` returns when
        it is None. When that equals the array's length the bands are drawn as
        given, whatever ``log`` says: ``kiln.master.spectrum(64)`` is already
        log-banded, so it plugs in as is. A longer input is reduced to fewer
        bars, each showing the largest value of its group of input bands. With
        ``log=True`` the groups grow on a log scale, as audio spectra are read
        (the right choice for a linear FFT of 512 bins into 64 bars);
        ``log=False`` makes every group the same size. The caps stay
        ``theme.SPECTRUM_HOLD`` seconds, then fall at ``theme.SPECTRUM_FALL``
        per second, timed by the frame clock. The bars are one
        ``rects`` call and the caps another. Read-only: a click on it
        never reaches the sketch.

        Args:
            name: The name shown on the row.
            fn: Called with no arguments, returns magnitudes in [0, 1].
            bands: How many bars to draw, or None for one per value of ``fn()``.
            log: How a longer input is reduced to fewer bars: True groups it on a log scale,
                False in even groups. Not used when the bar count equals the input length.
            tip: A tooltip shown after about 0.6 s of hover.

        Raises:
            TypeError: ``fn`` is not callable, or ``bands`` is not an int.
            ValueError: ``bands`` is less than 1.
        """
        if not callable(fn):
            raise TypeError(f"spectrum {name!r}: fn must be callable, got {fn!r}")
        if bands is not None:
            if isinstance(bands, bool) or not isinstance(bands, numbers.Integral):
                raise TypeError(f"spectrum {name!r}: bands must be an int, got {bands!r}")
            if bands < 1:
                raise ValueError(f"spectrum {name!r}: bands must be at least 1, got {bands}")
            bands = int(bands)
        self._add(Spectrum(name, fn, bands, bool(log), tip))

    def scope(
        self, name: str, fn: Callable[[], Sequence[float]], *, tip: str | None = None
    ) -> None:
        """Adds a scope: the waveform of ``fn()`` as one line across the row.

        The panel calls ``fn()`` once per frame it draws. It returns samples in
        [-1, 1] (a list or a numpy array); a value outside is clamped and NaN or
        infinity reads as 0. The first sample is at the left and the last at the
        right, over a faint centre line, and an empty array draws the centre
        line alone. The wave is one ``lines`` call however many samples it
        has. Read-only: a click on it never reaches the sketch.

        Args:
            name: The name shown on the row.
            fn: Called with no arguments, returns samples in [-1, 1].
            tip: A tooltip shown after about 0.6 s of hover.

        Raises:
            TypeError: ``fn`` is not callable.
        """
        if not callable(fn):
            raise TypeError(f"scope {name!r}: fn must be callable, got {fn!r}")
        self._add(Scope(name, fn, tip))

    def keyboard(
        self,
        name: str,
        low: str | int = "C3",
        octaves: int = 2,
        *,
        on_note: Callable[[int, float], None] | None = None,
        on_release: Callable[[int], None] | None = None,
        tip: str | None = None,
    ) -> None:
        """Adds a piano strip: white and black keys, lit while held.

        Notes are MIDI numbers, and note names follow the convention C4 = 60
        (so ``"A4"`` is 69). A press calls ``on_note(note, velocity)``, the
        velocity in (0, 1] from where the press landed on the key (lower is
        louder, as on a real key); letting go calls ``on_release(note)``.
        Dragging across keys releases the old note and plays the new one. A
        release off the strip still releases, and hiding the panel, removing it
        or the window losing focus releases every held note, so nothing hangs.

        Clicking the strip focuses it (an accent ring shows). While focused, the
        computer keyboard plays: A W S E D F T G Y H U J K are the keys from the
        C at or below ``low`` up to the next, and Z and X move that octave down
        and up. Esc, Tab or a click elsewhere ends the focus; no other key
        reaches the sketch meanwhile except the ones the strip does not use.

        It holds no Parameter, so presets skip it, and a press on it never reaches
        the sketch. With ``kiln.sound``, turn the number into Hz for a synth,
        ``440 * 2 ** ((note - 69) / 12)``: ``synth.note_on(kiln.note_to_freq(note),
        velocity)`` does it.

        Args:
            name: Names the row (it is not drawn).
            low: The lowest key: a note name (``"C3"``, ``"F#2"``, ``"Bb1"``) or a
                MIDI number.
            octaves: How many octaves of keys, at least 1.
            on_note: Called with ``(note, velocity)`` as a key goes down.
            on_release: Called with ``(note)`` as it comes up.
            tip: A tooltip shown after about 0.6 s of hover.

        Raises:
            ValueError: ``low`` is not a note, ``octaves`` is less than 1, or the
                strip goes past MIDI note 127.
            TypeError: A callback is not callable.
        """
        first = note_number(low)
        if isinstance(octaves, bool) or not isinstance(octaves, numbers.Integral) or octaves < 1:
            raise ValueError(f"keyboard {name!r}: octaves must be a whole number of at least 1")
        octaves = int(octaves)
        if first + 12 * octaves > 128:
            raise ValueError(f"keyboard {name!r}: {octaves} octaves from {low!r} pass note 127")
        self._check_callbacks("keyboard", name, on_note, on_release)
        self._add(Keyboard(name, first, octaves, on_note, on_release, tip))

    def pads(
        self,
        name: str,
        rows: int = 4,
        cols: int = 4,
        *,
        base: int = 36,
        on_note: Callable[[int, float], None] | None = None,
        on_release: Callable[[int], None] | None = None,
        tip: str | None = None,
    ) -> None:
        """Adds a grid of square pads, lit while held.

        Pad ``i``, counted row by row from the top left, plays ``base + i``: a
        press calls ``on_note(base + i, velocity)``, the velocity in (0, 1] from
        how far down the pad it landed (lower is louder), and letting go, anywhere,
        calls ``on_release(base + i)``. Hiding the panel or the window losing focus
        releases a held pad. Pads map naturally to drums: with ``kiln.sound``,
        ``drum.hit(velocity)``. They hold no Parameter, and a press on them never
        reaches the sketch.

        Args:
            name: Names the row (it is not drawn).
            rows: Pad rows, at least 1.
            cols: Pad columns, at least 1.
            base: The note of the top-left pad (36 is C2, a kick drum's usual note).
            on_note: Called with ``(note, velocity)``.
            on_release: Called with ``(note)``.
            tip: A tooltip shown after about 0.6 s of hover.

        Raises:
            ValueError: ``rows`` or ``cols`` is less than 1, or the grid goes past
                MIDI note 127 from ``base``.
            TypeError: A callback is not callable.
        """
        for label, count in (("rows", rows), ("cols", cols)):
            if isinstance(count, bool) or not isinstance(count, numbers.Integral) or count < 1:
                raise ValueError(f"pads {name!r}: {label} must be a whole number of at least 1")
        rows, cols = int(rows), int(cols)
        first = note_number(base)
        if first + rows * cols > 128:
            raise ValueError(f"pads {name!r}: {rows * cols} pads from note {base} pass note 127")
        self._check_callbacks("pads", name, on_note, on_release)
        width = self.width - 2 * theme.PAD
        self._add(Pads(name, rows, cols, first, on_note, on_release, width, tip))

    @staticmethod
    def _check_span(kind: str, name: str, param: Parameter, low: float, high: float) -> None:
        """Raises unless the Parameter's min is less than its max (``Parameter`` allows equal)."""
        lo, hi = _bounds(param)
        if not lo < hi:
            raise ValueError(f"{kind} {name!r}: min {low} must be less than max {high}")

    @staticmethod
    def _check_format(kind: str, name: str, format: object, samples: tuple) -> None:
        """Raises unless ``format`` is None or a ``str.format`` pattern for each sample."""
        if format is None:
            return
        if not isinstance(format, str):
            raise TypeError(f"{kind} {name!r}: format must be a str, got {format!r}")
        for sample in samples:
            try:
                format.format(sample)
            except (
                ValueError,
                IndexError,
                KeyError,
                AttributeError,
                TypeError,
                OverflowError,
            ) as error:
                raise ValueError(f"{kind} {name!r}: bad format {format!r}: {error}") from error

    @staticmethod
    def _check_callbacks(kind: str, name: str, *callbacks) -> None:
        for fn in callbacks:
            if fn is not None and not callable(fn):
                raise TypeError(f"{kind} {name!r}: a callback must be callable, got {fn!r}")

    def save(self, path: str | Path) -> None:
        """Writes every control's value to a JSON file, keyed by path.

        The file is one object, ``{"radius": 80.0, "Flow/speed": 0.4}``: each
        control's ``Parameter.path`` and its value in a form JSON holds (a
        colour, a pair and a choice have theirs). Read-only rows (labels,
        graphs, meters) are not saved.

        Args:
            path: The file to write, replacing it if it exists (it is written whole or not at all).
        """
        data = {key: param._to_json() for key, param in self._saved()}
        _write_atomic(Path(path), json.dumps(data, indent=2) + "\n")  # whole or not at all

    def load(self, path: str | Path) -> None:
        """Sets the controls from a file ``save`` wrote.

        Each value goes through its Parameter's setter, so it is converted and
        clamped to the Parameter's range, and ``on_change`` listeners run. A
        control missing from the file keeps its value. A key with no control
        here, or a value its control cannot take, gives a warning and is
        skipped; the rest load.

        Args:
            path: The file to read.

        Raises:
            FileNotFoundError: There is no such file.
            ValueError: The file is not a JSON object.
        """
        data = json.loads(Path(path).read_text())
        if not isinstance(data, dict):
            raise ValueError(f"{str(path)!r} is not a Gui preset: expected a JSON object")
        saved = dict(self._saved())
        for key, value in data.items():
            param = saved.get(key)
            if param is None:
                warnings.warn(f"Gui {self.title!r}: no control {key!r}, skipped", stacklevel=2)
                continue
            try:
                param._from_json(value)
            except (TypeError, ValueError) as error:
                warnings.warn(f"Gui {self.title!r}: {key!r}: {error}, skipped", stacklevel=2)

    def _saved(self) -> Iterator[tuple[str, Parameter]]:
        """The (path, Parameter) of every control a preset holds: not the read-only rows."""
        for row in self._rows:
            if row.saved:
                for param in row.parameters():
                    yield param.path, param

    def _add(self, widget: Widget, push: bool = False) -> None:
        """Appends a row, inside the folder being built if there is one.

        Each of the widget's Parameters gets its path, the open folders' names and
        its own joined by ``/``. A path already on this panel raises ValueError.
        """
        folders = [folder.name for folder in self._folders]
        paths = {}
        for param in widget.parameters():
            path = "/".join([*folders, param.name])
            if path in self._params or path in paths:
                raise ValueError(
                    f"Gui {self.title!r} already has a control at {path!r}: "
                    "give it another name, or put it in a folder"
                )
            paths[path] = param
        for path, param in paths.items():
            param._path = path
        self._params.update(paths)
        widget.gui = self
        if self._folders:
            widget.folder = self._folders[-1]
        self._rows.append(widget)
        if push and isinstance(widget, Folder):
            self._folders.append(widget)

    # --- layout -----------------------------------------------------------------------------

    @property
    def height(self) -> float:
        """The panel's height in points: the header, plus the rows unless collapsed."""
        shown = self._shown()
        if self.collapsed or not shown:
            return theme.HEADER
        rows = sum(row.height for row in shown) + theme.GAP * (len(shown) - 1)
        return theme.HEADER + 2 * theme.PAD + rows

    def _shown(self) -> list[Widget]:
        """The rows not hidden inside a folded folder, top to bottom."""
        return [row for row in self._rows if not row.hidden]

    def _layout(self) -> None:
        # Keep the header in the window, after a resize too.
        width, height = self._layer.window.renderer.size
        self.x = max(0.0, min(self.x, width - self.width))
        self.y = max(0.0, min(self.y, height - theme.HEADER))
        y = self.y + theme.HEADER + theme.PAD
        x, w = self.x + theme.PAD, self.width - 2 * theme.PAD
        for row in self._shown():
            row.rect = (x, y, w, row.height)
            y += row.height + theme.GAP

    def _contains(self, x: float, y: float) -> bool:
        return (
            self.visible
            and self.x <= x <= self.x + self.width
            and self.y <= y <= self.y + self.height
        )

    def _on_chevron(self, x: float, y: float) -> bool:
        return (
            self._contains(x, y)
            and y < self.y + theme.HEADER
            and x > self.x + self.width - theme.CHEVRON_ZONE
        )

    def _cursor_at(self, x: float, y: float) -> str | None:
        """The cursor to show with the pointer at (x, y): a kind (see ``GuiLayer``) or None."""
        if not self._contains(x, y):
            return None
        if y < self.y + theme.HEADER:
            return "hand" if self._on_chevron(x, y) else None
        if self.collapsed:
            return None
        self._layout()
        row = self._row_at(x, y)
        return None if row is None else row.cursor_at(x, y)

    def _row_at(self, x: float, y: float) -> Widget | None:
        """The shown row under (x, y), or None. A hidden row's ``rect`` is stale: skip it."""
        if self.collapsed:
            return None
        for row in self._rows:
            if not row.hidden and row.contains(x, y):
                return row
        return None

    # --- input (called by the window, before the sketch) -----------------------------------------

    def _press(self, x: float, y: float, button: int, modifiers: int) -> None:
        """A press on the panel (the layer hit-tested it). Only LEFT works the controls."""
        if button != MouseButton.LEFT:
            return
        if y < self.y + theme.HEADER:
            if self._on_chevron(x, y):
                self.collapsed = not self.collapsed
            else:
                self._grab = (x - self.x, y - self.y)
            return
        self._layout()
        row = self._row_at(x, y)
        if row is not None:
            self._active = row  # first: a press that raises still gets its release
            row.press(x, y, bool(modifiers & Key.SHIFT))

    def _drag(self, x: float, y: float, modifiers: int) -> None:
        if self._grab is not None:
            width, height = self._layer.window.renderer.size
            gx, gy = self._grab
            self.x = max(0.0, min(x - gx, width - self.width))
            self.y = max(0.0, min(y - gy, height - theme.HEADER))
        elif self._active is not None:
            self._active.drag(x, y, bool(modifiers & Key.SHIFT))

    def _release(self, x: float, y: float) -> None:
        """The gesture's button went up at (x, y).

        The gesture ends before the control hears of it, so a callback that raises
        (a button's ``on_click``) leaves no gesture behind to swallow the next click.
        """
        active, self._active, self._grab = self._active, None, None
        if active is not None:
            active.release(x, y)

    def _scroll(self, x: float, y: float, dx: float, dy: float) -> None:
        """A scroll over the panel: the row under the pointer may use it."""
        if y < self.y + theme.HEADER:
            return
        self._layout()
        row = self._row_at(x, y)
        if row is not None:
            row.scroll(x, y, dx, dy)

    def _cancel(self) -> None:
        """Ends the gesture without a release (the panel was hidden or removed)."""
        if self._active is not None:
            self._active.cancel()
        self._grab = self._active = None

    # --- drawing (called by the window, after App.draw, inside the overlay) ----------------------

    def _draw(self, fonts: Fonts, hot: bool) -> None:
        """Draws the panel; ``hot``: it is the one the pointer is on (or held by), for hover."""
        if not self._visible:
            return
        self._layout()
        window = self._layer.window
        mx, my = window.mouse_x, window.mouse_y
        hovered = self._row_at(mx, my) if hot and self._grab is None else None
        if self._active is not None:
            hovered = self._active
        self._chevron = ease(self._chevron, 1.0 if hot and self._on_chevron(mx, my) else 0.0)

        # Pass 1: every shape (one SDF segment).
        x, y, w, h = self.x, self.y, self.width, self.height
        radius = theme.PANEL_RADIUS
        shadow(x, y, w, h, radius, theme.SHADOW)
        rounded(x, y, w, h, radius, theme.PANEL_FILL)
        outline(x + 0.5, y + 0.5, w - 1, h - 1, radius - 0.5, theme.HAIRLINE, 1)
        fill(theme.GRIP)
        for i in range(3):
            for j in range(2):
                circle(x + theme.GRIP_X + j * 4, y + theme.GRIP_Y + i * 4, 1.1)
        chevron(
            x + w - theme.CHEVRON_INSET,
            y + theme.HEADER / 2,
            not self.collapsed,
            lerp(theme.CHEVRON_ALPHA, self._chevron),
        )
        shown = self._shown()
        if not self.collapsed and shown:
            fill(theme.DIVIDER)
            rect(x + 1, y + theme.HEADER - 1, w - 2, 1)
            for row in shown:
                row.draw_shapes(fonts, self._accent, row is hovered)
            for row in shown:
                row.draw_gradients()
            for row in shown:
                row.draw_marks(self._accent)

        # Pass 2: every string (one text segment: all fonts share one atlas).
        fonts.draw(
            fonts.title, self.title, x + theme.TITLE_X, y + theme.HEADER / 2, theme.TITLE_INK
        )
        if not self.collapsed:
            for row in shown:
                row.draw_text(fonts)
