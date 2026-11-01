"""The live window's side of ``kiln.launch``: it runs in the window's own process.

The window is created and run on this process's main thread. The caller's messages are read
once per frame by a frame hook, on that same thread, and every reply is sent from it:

- ``{"kind": "set", "id", "name", "value"}``: sets a Parameter; answered with an ``ack``.
- ``{"kind": "snapshot", "id"}``: the next frame is read back after it is drawn.
- ``{"kind": "stop"}``: the window closes after the frame in progress. SIGTERM does the same.

The window sends ``ready`` once ``setup`` has run (after taking over the Parameter values it
was launched with, when it replaces an earlier window of the same sketch), ``changed``
whenever a Parameter's value changes (whoever changed it: the Gui panel, the sketch or a
``set``), and ``died`` with the error if the sketch fails.
"""

import os
import signal
import threading
from functools import partial
from multiprocessing.connection import Connection
from typing import Any

import kiln
from kiln import _state, notebook

# How long a window may take to close after SIGTERM before it is ended outright.
_TERM_GRACE = 5.0


def _on_sigterm(signum: int, frame: Any) -> None:
    """Closes the window in order (``App.exit``, the SynthPanel save, audio and MIDI closed):
    what the caller's exit sends to a daemon child, ahead of ``shutdown``'s own stop. A sketch
    that never reaches its next frame is ended after ``_TERM_GRACE``, so a hung window cannot
    hold the caller's exit."""
    kiln.call_soon(kiln.exit)
    timer = threading.Timer(_TERM_GRACE, os._exit, args=(1,))
    timer.daemon = True
    timer.start()


class _Link:
    """The window's end of the pipe, hooked into the app's frame."""

    def __init__(
        self,
        conn: Connection,
        target: dict[str, Any],
        seed: dict[str, Any],
        carried: list[tuple[str, str, str, Any]],
    ) -> None:
        self.conn = conn
        self.target = target
        self.carried = carried  # (label, path, name, value) from the window this one replaces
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

    def send(self, message: dict[str, Any]) -> None:
        try:
            with self.sending:
                self.conn.send(message)
        except OSError:  # the caller is gone
            # Queued, not called: this may run on a sketch's thread, or with no window open,
            # where kiln.exit() raises. The window closes at its next frame.
            kiln.call_soon(kiln.exit)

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
                "code": notebook._code(self.target),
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
) -> None:
    """The window process's main thread: runs the sketch in a real window until it closes."""
    # Closing is the caller's stop message, the window's own close button or ESC; a Ctrl-C at
    # the terminal reaches the whole process group and must not kill the window.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    signal.signal(signal.SIGTERM, _on_sigterm)
    # No environment is set here: the window is the one the user asked for, focused, and a
    # webcam sketch may use the camera.
    notebook._keep_unchanged_modules()
    try:
        with notebook._seeding(seed) as record:
            link = _Link(conn, target, record, carried)
            app = notebook._load_target(target)()
            link.wrap(app)
            kiln.run(app, size[0], size[1], title=title, fps=fps)
    except BaseException as error:
        try:
            conn.send({"kind": "died", "error": notebook._describe(error)})
        except OSError:
            pass
