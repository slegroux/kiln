"""Opening a window off macOS fails with a clear error, before glfw is touched."""

import pytest

from kiln import _window


def test_window_off_macos_raises_clear_error(monkeypatch):
    monkeypatch.setattr(_window.sys, "platform", "linux")
    monkeypatch.setattr(_window, "_acquire_glfw", pytest.fail)
    with pytest.raises(RuntimeError, match=r"macOS \(Apple Silicon\) only.*this is linux"):
        _window.GlfwWindow(64, 64, visible=False)


def test_window_on_macos_reaches_context_creation(monkeypatch):
    class ReachedError(Exception):
        pass

    def stop(background=False):
        raise ReachedError

    monkeypatch.setattr(_window.sys, "platform", "darwin")
    monkeypatch.setattr(_window, "_acquire_glfw", stop)
    with pytest.raises(ReachedError):
        _window.GlfwWindow(64, 64, visible=False)
