"""The live window's side of ``kiln.launch``: it runs in the window's own process.

The window is created and run on this process's main thread. The caller's messages are read
once per frame by a frame hook, on that same thread, and every reply is sent from it:

- ``{"kind": "set", "id", "name", "value"}``: sets a Parameter; answered with an ``ack``.
- ``{"kind": "material", "id", "name", "glsl"}``: loads the material of the app's Shader
  attribute ``name``; answered with an ``ack``, whose error names the user's lines when the code
  does not compile (the window keeps the material it had).
- ``{"kind": "snapshot", "id"}``: the next frame is read back after it is drawn.
- ``{"kind": "stop"}``: the window closes after the frame in progress.

The window sends ``ready`` once ``setup`` has run (after taking over the Parameter values it
was launched with, and the materials, when it replaces an earlier window of the same sketch),
``changed``
whenever a Parameter's value changes (whoever changed it: the Gui panel, the sketch or a
``set``), ``swapped`` (name, glsl) after a ``material`` swap landed, and ``died`` with the
error if the sketch fails.
"""

import signal
import threading
from functools import partial
from multiprocessing.connection import Connection
from typing import Any

import kiln
from kiln import _state, notebook


class _Link:
    """The window's end of the pipe, hooked into the app's frame."""

    def __init__(
        self,
        conn: Connection,
        seed: dict[str, Any],
        carried: list[tuple[str, str, str, Any]],
        materials: dict[str, str],
    ) -> None:
        self.conn = conn
        self.carried = carried  # (label, path, name, value) from the window this one replaces
        self.materials = materials  # {Shader attribute: GLSL}; the carried ones, then the swapped
        self.dropped: list[str] = []
        self.seed = seed  # the record kept by notebook._seeding
        self.app: Any = None
        self.snapshots: list[int] = []
        self.sending = threading.Lock()  # a Parameter may change on a thread of the sketch's

    def wrap(self, app: Any) -> None:
        """Attaches to ``app`` once its ``setup`` has run, and watches its ``draw``."""
        setup, draw = app.setup, app.draw

        def set_up() -> None:
            setup()
            self.take_over(app)
            self.attach(app)

        def drawn() -> None:
            began = kiln.clock.time if self.snapshots else 0.0  # the frame's time, not after it
            draw()
            if self.snapshots:
                self.snapshot(began)

        app.__dict__["setup"] = set_up
        app.__dict__["draw"] = drawn

    def take_over(self, app: Any) -> None:
        """Sets the Parameters the replaced window had, by label, then path, then name.

        A fallback (path or name) never lands on a Parameter that has a value of its own among
        the carried ones. A Parameter that is no longer there, or cannot take the value (its
        range, or its kind, changed), is dropped.
        """
        entries = notebook._entries(app)
        carried_labels = {label for label, _, _, _ in self.carried}
        for label, path, name, value in self.carried:
            for candidate in (label, path, name):
                try:
                    found = entries[notebook._find(entries, candidate)][0]
                    if found != label and found in carried_labels:
                        continue
                    notebook._set_parameter(app, found, value, required=True)
                    break
                except (ValueError, TypeError):
                    continue
            else:
                self.dropped.append(label)
        carried_materials, self.materials = self.materials, {}
        for name, glsl in carried_materials.items():
            try:
                notebook._swap_material(app, name, glsl)
                self.materials[name] = glsl
            except Exception as e:  # the Shader is gone, or the material no longer compiles
                self.dropped.append(f"material {name} ({type(e).__name__}: {e})")

    def send(self, message: dict[str, Any]) -> None:
        try:
            with self.sending:
                self.conn.send(message)
        except OSError:  # the caller is gone
            kiln.exit()

    def attach(self, app: Any) -> None:
        self.app = app
        for label, parameter in notebook._parameters(app):
            parameter.on_change(partial(self.changed, label))
        _state.frame_hooks.append(self.poll)
        self.send(
            {
                "kind": "ready",
                "entries": notebook._entries(app),
                "values": notebook._values(app),
                "seed": self.seed["seed"],
                "materials": self.materials,
                "dropped": self.dropped,
            }
        )

    def changed(self, label: str, value: Any) -> None:
        self.send({"kind": "changed", "label": label, "value": value})

    def poll(self) -> None:
        """Handles the caller's messages; runs every frame, on the window's thread."""
        try:
            while self.conn.poll(0):
                message = self.conn.recv()
                try:
                    self.handle(message)
                except Exception as error:  # a bad message must not leave the window deaf
                    self.send(
                        {
                            "kind": "ack",
                            "id": message.get("id"),
                            "ok": False,
                            "error": notebook._describe(error),
                        }
                    )
        except Exception:  # the pipe is gone, or a message cannot be read
            kiln.exit()

    def handle(self, message: dict[str, Any]) -> None:
        kind = message["kind"]
        if kind == "stop":
            kiln.exit()
        elif kind == "snapshot":
            self.snapshots.append(message["id"])
        elif kind == "material":
            reply = {"kind": "ack", "id": message["id"], "ok": True}
            try:
                notebook._swap_material(self.app, message["name"], message["glsl"])
                self.materials[message["name"]] = message["glsl"]
                self.send({"kind": "swapped", "name": message["name"], "glsl": message["glsl"]})
            except Exception as error:
                reply.update(ok=False, error=f"{type(error).__name__}: {error}")
            self.send(reply)
        elif kind == "set":
            reply: dict[str, Any] = {"kind": "ack", "id": message["id"], "ok": True}
            try:
                parameter = notebook._set_parameter(
                    self.app, message["name"], message["value"], required=True
                )
                reply["value"] = parameter.value
            except Exception as error:
                reply.update(ok=False, error=f"{type(error).__name__}: {error}")
            self.send(reply)

    def snapshot(self, began: float) -> None:
        """Reads back the frame just drawn (the art, without the Gui panels); ``began`` is the
        clock's time at the start of the frame."""
        renderer = _state.renderer
        renderer.flush()
        pixels = renderer.read_pixels()
        ratio = pixels.shape[1] / kiln.window.size[0]
        message = {
            "kind": "snapshot",
            "ok": True,
            "pixels": pixels,
            "t": began,
            "pixel_ratio": ratio,
            "size": tuple(kiln.window.size),
            "fps": kiln.clock.target_fps or None,
            "values": notebook._values(self.app),
            "materials": self.materials,
            "seed": self.seed["seed"],
        }
        ids, self.snapshots = self.snapshots, []
        for request_id in ids:
            self.send({**message, "id": request_id})


def window_main(
    conn: Connection,
    target: dict[str, Any],
    size: tuple[int, int],
    title: str,
    fps: float | None,
    seed: int | None,
    carried: list[tuple[str, str, str, Any]],
    materials: dict[str, str],
) -> None:
    """The window process's main thread: runs the sketch in a real window until it closes."""
    # Closing is the caller's stop message, the window's own close button or ESC; a Ctrl-C at
    # the terminal reaches the whole process group and must not kill the window.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    # No environment is set here: the window is the one the user asked for, focused, and a
    # webcam sketch may use the camera.
    try:
        with notebook._seeding(seed) as record:
            link = _Link(conn, record, carried, materials)
            app = notebook._load_target(target)()
            link.wrap(app)
            kiln.run(app, size[0], size[1], title=title, fps=fps)
    except BaseException as error:
        try:
            conn.send({"kind": "died", "error": notebook._describe(error)})
        except OSError:
            pass
