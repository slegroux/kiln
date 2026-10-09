"""Process-wide state shared by the window, the renderer and the drawing functions.

Kiln mirrors openFrameworks' global-function style: ``kiln.draw_circle`` and
friends find the current renderer here instead of taking it as an argument.
The window sets these attributes when it opens and resets them when it closes.
"""


class _NotRunning:
    """Placeholder renderer that explains why drawing outside an App fails."""

    def __getattr__(self, name: str):
        raise RuntimeError(
            "Kiln drawing functions need a running App: call them from App.setup, "
            "App.update or App.draw, inside kiln.run() or kiln.testing.render_frames()."
        )


NOT_RUNNING = _NotRunning()

# The current Renderer2D, or NOT_RUNNING when no window is open.
renderer = NOT_RUNNING
# The current GlfwWindow, or None.
window = None
# The App being run, or None.
app = None


def reset() -> None:
    """Forgets the current window, renderer and app."""
    global renderer, window, app
    renderer = NOT_RUNNING
    window = None
    app = None
