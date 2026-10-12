"""App hooks renamed in 0.2.0 fail loudly instead of never being called. No GPU."""

import pytest

import kiln


def test_an_app_that_defines_drag_event_is_refused():
    message = "drag_event was renamed to files_dropped in 0.2.0"  # rename_api: keep
    with pytest.raises(TypeError, match=message):

        class Sketch(kiln.App):
            def drag_event(self, info):  # rename_api: keep
                pass


def test_files_dropped_and_other_subclasses_are_fine():
    class Sketch(kiln.App):
        def files_dropped(self, info):
            pass

    class Child(Sketch):
        pass

    assert issubclass(Child, kiln.App)
