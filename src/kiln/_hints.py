"""What to write instead: the words of the errors for a wrong name or a wrong sketch.

``kiln.__getattr__`` imports it only when a name is missing.
"""

import difflib
import re

# Names other creative-coding tools have, in snake case, and what Kiln has for each. Every
# ``kiln.`` name here is checked by tests/test_hints.py.
_INSTEAD = {
    "width": "kiln.window.width",
    "height": "kiln.window.height",
    "mouse_x": "kiln.mouse.x",
    "mouse_y": "kiln.mouse.y",
    "mouse_is_pressed": "kiln.mouse.pressed",
    "frame_count": "kiln.clock.frame",
    "frame_rate": "kiln.clock.target_fps",
    "fps": "kiln.clock.fps",
    "dt": "kiln.clock.dt",
    "delta_time": "kiln.clock.dt",
    "time": "kiln.clock.time",
    "millis": "kiln.clock.time, in seconds",
    "create_canvas": "kiln.run(Sketch(), width, height)",
    "size": "kiln.run(Sketch(), width, height)",
    "push": "`with kiln.transform():` for the position, `with kiln.style():` for the colours",
    "pop": "`with kiln.transform():` or `with kiln.style():`, which end with the block",
    "no_fill": "kiln.fill(None)",
    "no_stroke": "kiln.stroke(None)",
    "stroke_weight": "kiln.stroke(width=2)",
    "stroke_width": "kiln.stroke(width=2)",
    "square": "kiln.rect(x, y, size, size)",
    "point": "kiln.circle(x, y, 1)",
    "polygon": "`with kiln.shape(close=True):` and kiln.vertex(x, y)",
    "begin_shape": "`with kiln.shape():` and kiln.vertex(x, y)",
    "end_shape": "`with kiln.shape(close=True):`, which ends with the block",
    "blend_mode": "kiln.blend",
    "rotate_x": "kiln.rotate(angle, axis=(1, 0, 0))",
    "rotate_y": "kiln.rotate(angle, axis=(0, 1, 0))",
    "rotate_z": "kiln.rotate(angle)",
    "constrain": "kiln.clamp",
    "image": "kiln.Image(path) in setup, and its draw(x, y)",
    "load_image": "kiln.Image(path)",
    "load_font": "kiln.Font(path, size)",
    "text_font": "kiln.text(..., font=kiln.Font(path, size))",
    "text_size": "kiln.text(..., font=kiln.Font(path, size))",
    "load_shader": "kiln.Shader",
    "create_shader": "kiln.Shader",
    "create_graphics": "kiln.Fbo(width, height)",
    "save": "kiln.save_screen",
    "save_canvas": "kiln.save_screen",
    "key_is_down": 'ord("a") in kiln.keys',
}


def missing(name: str, names: list[str]) -> str:
    """The message for ``kiln.<name>``, which does not exist: with what to write, when known.

    Args:
        name: The name asked for.
        names: The names Kiln has.
    """
    said = f"module 'kiln' has no attribute {name!r}"
    if name.startswith("_"):  # asked for by Python and its tools, not by a sketch
        return said
    snake = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", name).lower()
    if snake in _INSTEAD:
        return f"{said}: use {_INSTEAD[snake]}"
    public = {other.lower(): other for other in names if not other.startswith("_")}
    close = [snake] if snake in public else difflib.get_close_matches(snake, public, 1, 0.75)
    return f"{said}: did you mean kiln.{public[close[0]]}?" if close else said


def not_a_sketch(app: object, call: str) -> str:
    """The message for ``call(app)`` when ``app`` is not an instance of a ``kiln.App`` class."""
    from kiln.app import App

    if isinstance(app, type) and issubclass(app, App):
        name = app.__name__
        return f"{call} takes a sketch, not its class: write {call}({name}(), ...)"
    kind = (
        f"the function {app.__name__}" if callable(app) and hasattr(app, "__name__") else repr(app)
    )
    return (
        f"{call} takes a sketch, an instance of a class made from kiln.App "
        f"(class Sketch(kiln.App): ..., then {call}(Sketch(), ...)); got {kind}"
    )
