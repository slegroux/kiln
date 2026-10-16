"""show_video's frame selection: which frames a late start and a time-lapse record (no GPU)."""

import importlib.util
from pathlib import Path

import pytest

DOCS = Path(__file__).resolve().parent.parent / "docs"


@pytest.fixture(scope="module")
def render_module():
    spec = importlib.util.spec_from_file_location("docs_render", DOCS / "_render.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    yield module
    module._video.update(frames=60, fps=30, page=None, count=0)
    module._sound.update(page="sound", count=0, clip=None)


def test_every_frame_by_default(render_module):
    assert render_module._video_frames(4, 0, 1) == (4, range(0, 4))


def test_a_late_start_renders_the_lead_in_without_recording_it(render_module):
    rendered, kept = render_module._video_frames(4, 30, 1)
    assert rendered == 34 and list(kept) == [30, 31, 32, 33]


def test_a_time_lapse_counts_every_rendered_frame(render_module):
    # Events are numbered by rendered frame, so the skipped frames still count.
    rendered, kept = render_module._video_frames(4, 2, 3)
    assert rendered == 12 and list(kept) == [2, 5, 8, 11]


@pytest.mark.parametrize("frames, start, every", [(0, 0, 1), (4, -1, 1), (4, 0, 0), (4, 0, -2)])
def test_bad_values_are_refused(render_module, frames, start, every):
    with pytest.raises(ValueError):
        render_module._video_frames(frames, start, every)


@pytest.mark.parametrize("fps, video_fps", [(20, 30), (60, 25), (45, 30), (0, 30), (60, 0)])
def test_record_visual_refuses_an_fps_that_is_not_a_multiple(render_module, fps, video_fps):
    # Refused before any rendering: the app is never touched.
    with pytest.raises(ValueError, match="multiple of video_fps"):
        render_module.record_visual(None, fps=fps, video_fps=video_fps)
