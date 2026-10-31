"""The device callback and its guards, exercised without an audio device.

The compiled PortAudio callback (``_engine._callback``) is called through
ctypes with fake PortAudio arguments, so CI compiles and runs exactly the code
the audio thread runs.
"""

import ctypes
import ctypes.util
import importlib.util
import inspect
import math
import sys

import numpy as np
import pytest

import kiln
from kiln.sound import _cache, _engine, _fntable, _shared
from kiln.sound._kernel import S_VOL, mix
from kiln.sound._shared import (
    H_LAYOUT,
    H_OUT_CH,
    H_SR,
    LAYOUT_ID,
    RING_LEN,
    RING_OFF,
    V_ACTIVE,
    V_FREQ,
    V_GATE,
    V_GEN,
    V_VELOCITY,
)
from kiln.sound.offline import render

FLOATS = ctypes.POINTER(ctypes.c_float)
DOUBLES = ctypes.POINTER(ctypes.c_double)


def voice_of(synth) -> int:
    """The block offset of ``synth``'s one sounding voice."""
    voices = _shared.block[_shared.VOICE_OFF : _shared.PARAM_OFF].reshape(-1, _shared.VOICE_W)
    (row,) = np.flatnonzero((voices[:, V_ACTIVE] == 1.0) & (voices[:, V_GEN] == synth._gen))
    return _shared.VOICE_OFF + int(row) * _shared.VOICE_W


def call_device_callback(block, out, inp, frames, now, dac):
    """Calls the cfunc the way PortAudio does: raw pointers, (adc, current, dac) times."""
    times = np.array([now, now, dac], dtype=np.float64)
    return _engine._callback.ctypes(
        inp.ctypes.data_as(FLOATS),
        out.ctypes.data_as(FLOATS),
        frames,
        times.ctypes.data_as(DOUBLES),
        0,
        block.ctypes.data_as(DOUBLES),
    )


def test_device_callback_renders_what_mix_renders():
    synth = kiln.Synth()
    synth.note_on(220)
    render(0.05)
    frames, channels = 256, int(_shared.block[H_OUT_CH])
    state = _shared.block.copy()

    by_mix = state.copy()
    out_mix = np.zeros(frames * channels, dtype=np.float32)
    assert mix(by_mix, out_mix, np.zeros(0, dtype=np.float32), frames, 1.0, 1.01)

    by_device = state.copy()
    out_device = np.zeros(frames * channels, dtype=np.float32)
    status = call_device_callback(
        by_device, out_device, np.zeros(1, dtype=np.float32), frames, 1.0, 1.01
    )

    assert status == 0  # paContinue
    assert np.abs(out_mix).max() > 0.05  # the note sounds
    assert np.array_equal(out_device, out_mix)
    assert np.array_equal(by_device, by_mix)  # same voice state, clocks and ring


def test_a_block_with_another_layout_stamp_renders_silence():
    stale = _shared.block.copy()
    stale[H_LAYOUT] = LAYOUT_ID + 1
    before = stale.copy()
    out = np.ones(512, dtype=np.float32)
    assert not mix(stale, out, np.zeros(0, dtype=np.float32), 256, 0.0, 0.0)
    assert not out.any()
    assert np.array_equal(stale, before)

    out = np.full(512, 7.0, dtype=np.float32)
    status = call_device_callback(stale, out, np.zeros(1, dtype=np.float32), 256, 0.0, 0.0)
    assert status == 2  # paAbort: the device callback never touches a block it was not built for
    assert np.all(out == 7.0)
    assert np.array_equal(stale, before)


def test_a_stale_kernel_refuses_to_render_or_open_the_device():
    _shared.block[H_LAYOUT] = LAYOUT_ID + 1  # what a kernel from a stale cache sees
    try:
        with pytest.raises(RuntimeError, match="stale Numba cache"):
            render(0.1)
        with pytest.raises(RuntimeError, match=r"\*\.nb\[ic\]"):
            _engine.open_stream(48000, 256, 2, 0, None)  # refused before PortAudio loads
    finally:
        _shared.block[H_LAYOUT] = LAYOUT_ID
    render(0.01)


def test_the_layout_stamp_is_exact_in_float64():
    assert LAYOUT_ID == int(LAYOUT_ID) and 0 < LAYOUT_ID < 2**53
    assert _shared.block[H_LAYOUT] == LAYOUT_ID


def test_cache_hygiene_says_so_once_when_the_cache_was_rebuilt(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(_cache, "_cache_folders", lambda: [tmp_path])
    monkeypatch.delenv("KILN_AUDIO", raising=False)
    _cache.clear_stale()  # no stamp yet: the next compile is a cold one
    assert "compiling the sound engine" in capsys.readouterr().err
    _cache.clear_stale()  # the stamp matches: a warm start is silent
    assert capsys.readouterr() == ("", "")


def test_cache_hygiene_is_silent_offline(tmp_path, monkeypatch, capsys):
    # Tests, docs renders and CI run offline: nobody waits, and a docs cell would freeze the line.
    monkeypatch.setattr(_cache, "_cache_folders", lambda: [tmp_path])
    monkeypatch.setenv("KILN_AUDIO", "offline")
    _cache.clear_stale()  # rebuilt, but silent
    assert capsys.readouterr() == ("", "")
    assert (tmp_path / _cache.STAMP_NAME).is_file()


def test_the_first_instrument_installs_every_built_in_cfunc(monkeypatch):
    table = range(_shared.FN_OFF, _shared.FN_OFF + max(_fntable.MODULES) + 1)
    monkeypatch.setattr(_fntable, "_builtin_installed", False)
    try:
        _shared.block[list(table)] = 0.0
        kiln.Synth()
        for entry in _fntable.MODULES:
            assert _shared.block[_shared.FN_OFF + entry] == _fntable.function(entry).address
    finally:
        _fntable.install_builtin()  # the other tests share the block


def test_cache_hygiene_deletes_compiled_code_from_other_sources(tmp_path, monkeypatch):
    monkeypatch.setattr(_cache, "_cache_folders", lambda: [tmp_path])
    old = [tmp_path / "_kernel.mix-1.py313.nbi", tmp_path / "_kernel.mix-1.py313.1.nbc"]
    for path in old:
        path.write_bytes(b"old")
    (tmp_path / _cache.STAMP_NAME).write_text("another build")
    other = tmp_path / "_kernel.cpython-313.pyc"
    other.write_bytes(b"pyc")

    _cache.clear_stale()
    assert not any(path.exists() for path in old) and other.exists()

    fresh = tmp_path / "_kernel.mix-1.py313.nbi"
    fresh.write_bytes(b"new")
    _cache.clear_stale()  # the stamp now matches: the new cache stays
    assert fresh.exists()


def test_non_finite_velocity_and_freq_are_rejected():
    synth = kiln.Synth()
    for velocity in (math.nan, math.inf, -math.inf):
        with pytest.raises(ValueError, match="velocity must be a finite number"):
            synth.note_on(220, velocity=velocity)
    for freq in (math.nan, math.inf, 0.0, -5.0):
        with pytest.raises(ValueError, match="freq must be a positive number"):
            synth.note_on(freq)


def test_freq_above_nyquist_is_clamped_to_it():
    synth = kiln.Synth()
    synth.note_on(1e19)
    nyquist = 0.5 * _shared.block[H_SR]
    audio = render(0.2)[:, 0]
    voice = voice_of(synth)
    assert _shared.block[voice + V_FREQ] == nyquist
    assert np.all(np.isfinite(audio))
    assert abs(float(audio[4800:].mean())) < 1e-3  # no DC offset
    synth.note_off(1e19)  # the note is still known by the pitch it was played at
    render(0.01)
    assert _shared.block[voice + V_GATE] == 0.0


def test_a_nan_voice_turns_into_silence():
    synth = kiln.Synth()
    synth.note_on(220)
    render(0.05)
    state = _shared.block.copy()
    # A NaN that got past Python (a future DSP bug) poisons the voice, and so the bus.
    state[voice_of(synth) + V_VELOCITY] = math.nan
    out = np.ones(512, dtype=np.float32)
    assert mix(state, out, np.zeros(0, dtype=np.float32), 256, 0.0, 0.0)
    # Silence, not NaN, once the limiter's lookahead has let out the last good samples.
    latency = round(kiln.master.limiter.lookahead * 48000)
    assert np.all(np.isfinite(out)) and not out[2 * latency :].any()
    ring = state[RING_OFF : RING_OFF + RING_LEN]
    assert np.all(np.isfinite(ring))


@pytest.mark.parametrize("kind", [0, 14, 15, 99])  # 2: the sample; 12, 13: bank, crowd
def test_a_voice_of_an_unknown_kind_is_deactivated_instead_of_leaking(kind):
    synth = kiln.Synth()
    synth.note_on(220)
    render(0.05)
    state = _shared.block.copy()
    v = voice_of(synth)
    state[v + _shared.V_KIND] = kind  # a corrupt kind, or one no kernel branch renders
    out = np.zeros(512, dtype=np.float32)
    assert mix(state, out, np.zeros(0, dtype=np.float32), 256, 0.0, 0.0)
    assert state[v + V_ACTIVE] == 0.0
    assert not out.any() or np.all(np.isfinite(out))


def test_volume_glide_to_zero_snaps_to_zero_instead_of_going_subnormal():
    synth = kiln.Synth()
    synth.note_on(220)
    render(0.05)
    synth.volume = 0.0
    render(0.5)
    # Exactly 0: no subnormal tail.
    assert _shared.block[voice_of(synth) + _shared.V_STATE + S_VOL] == 0.0


def test_missing_portaudio_on_linux_names_libportaudio(monkeypatch):
    monkeypatch.setattr(_engine, "_pa", None)
    monkeypatch.setitem(sys.modules, "_sounddevice_data", None)  # as on Linux: not bundled
    monkeypatch.setattr(ctypes.util, "find_library", lambda name: None)
    with pytest.raises(RuntimeError, match="libportaudio") as error:
        _engine._portaudio()
    assert "extra" not in str(error.value)

    monkeypatch.setattr(importlib.util, "find_spec", lambda name, *args: None)
    with pytest.raises(ImportError, match=r'pip install "kiln-gl\[sound\]"'):
        _engine._portaudio()  # without sounddevice at all, the extra is what is missing


def test_a_portaudio_preload_failure_is_raised_where_the_library_is_needed(monkeypatch):
    from kiln.sound import _portaudio

    monkeypatch.setattr(_engine, "_pa", None)
    monkeypatch.setitem(sys.modules, "_sounddevice_data", None)
    monkeypatch.setattr(ctypes.util, "find_library", lambda name: None)
    _portaudio.preload()  # on a thread, as an instrument does before importing Numba
    with pytest.raises(RuntimeError, match="libportaudio"):
        _engine._portaudio()
    assert _portaudio._preload is None and not _portaudio._result


def test_cache_hygiene_survives_a_changed_numba_internal(monkeypatch):
    def moved():
        raise ImportError("numba.core.caching moved")

    monkeypatch.setattr(_cache, "_cache_folders", moved)
    _cache.clear_stale()  # must not raise: the block's stamp is the guarantee


CLEAR_FIRST = """
import sys
from numba.core.dispatcher import Dispatcher
from kiln.sound import _cache

calls = []

def spy():
    # The compiled functions that existed (could load from the cache) when it ran.
    defined = [f"{name}.{attr}" for name, module in list(sys.modules.items())
               if name.startswith("kiln.sound") and module is not None
               for attr, value in list(vars(module).items()) if isinstance(value, Dispatcher)]
    calls.append(defined)

_cache.clear_stale = spy
import kiln.sound._kernel, kiln.sound._events, kiln.sound.analysis  # noqa: E401
assert calls == [[]], calls  # once, before any compiled function existed
print("ok")
"""


@pytest.mark.slow
def test_importing_atomics_clears_a_stale_cache_once_before_anything_compiles():
    # _atomics is the lowest compiling module: it runs the cleanup on import, before any
    # module with compiled code loads, and no later module runs it again (N5, N6).
    import subprocess

    done = subprocess.run(
        [sys.executable, "-c", CLEAR_FIRST], capture_output=True, text=True, timeout=300
    )
    assert done.returncode == 0 and done.stdout.strip() == "ok", done.stderr


def test_sound_stream_open_defaults_are_the_shared_defaults():
    # Written out in the signature so the reference page shows numbers, not names.
    defaults = inspect.signature(kiln.SoundStream.open).parameters
    assert defaults["sample_rate"].default == _shared.DEFAULT_SAMPLE_RATE
    assert defaults["buffer_size"].default == _shared.DEFAULT_BUFFER_SIZE
    assert defaults["output_channels"].default == _shared.DEFAULT_OUTPUT_CHANNELS
