"""The crowd voice recovers from a control that was NaN, as the bank does."""

import gc
import math

import numpy as np
import pytest

from kiln.sound import _fntable, _shared
from kiln.sound._shared import P_CTRL
from kiln.sound.instrument import _Crowd
from kiln.sound.offline import render


def _set(crowd, **controls):
    for index, value in controls.items():
        _shared.block[_shared.param(crowd._slot, P_CTRL + getattr(_shared, index))] = value
    _shared.publish()  # the audio thread reads the params a publish announces


@pytest.mark.parametrize("bad", ["CROWD_COUNT", "CROWD_LOUDNESS", "CROWD_PITCH", "CROWD_SPREAD"])
def test_a_nan_control_does_not_silence_the_crowd_for_good(bad):
    _fntable.install(_shared.FN_CROWD)
    crowd = _Crowd(polyphony=1)
    finite = {
        "CROWD_COUNT": 30.0,
        "CROWD_LEVEL": 0.05,
        "CROWD_LOUDNESS": 1.0,
        "CROWD_PITCH": 300.0,
        "CROWD_SPREAD": 0.5,
    }
    try:
        _set(crowd, **finite)
        crowd._note_on_at(0.0, 1.0, 1.0)
        render(0.2)
        _set(crowd, **{bad: math.nan})
        render(0.1)
        _set(crowd, **finite)
        render(0.5)  # the level glides to its target, however long the NaN stood
        audio = render(0.5).astype(np.float64)
        assert np.isfinite(audio).all()
        assert audio.std() > 1e-4, "the crowd stayed silent"
    finally:
        crowd._note_off_at(0.0, 1.0)
        del crowd
        gc.collect()
        render(0.1)
