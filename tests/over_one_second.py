"""The tests that may take over a second without being marked ``slow``, each with its reason.

The creep guard (``tests/_slow_report.py``) names every other one. Keys are ``fnmatch``
patterns on the test's node id, so one entry can cover a file or a parametrized family. Add
an entry only when the time is the point of the test; otherwise speed the test up, or mark it
``slow``. Seeded 2026-10-17 from two runs of the gate's selection (6 workers, load 7): a test
near 1 s moves in and out with the load, so the list holds both runs' offenders.
"""

ALLOWED: dict[str, str] = {
    # Numba compiles an Agent class on first use (1-17 s each, more cold): that is what these
    # test, and a smaller class would test less. Kept to the agents' own files.
    "tests/test_agents_class*.py::*": "numba compiles an Agent class; the compile is the test",
    "tests/test_agents_steer_more.py::*": "compiles and runs a steering Agent class",
    "tests/test_agents_fields.py::*": "compiles and runs a Field/Agent class",
    "tests/test_agents_brains.py::*": "trains generations of brains in compiled code",
    "tests/test_agents_claude.py::*cli_folder*": "starts and kills a real child process",
    # Seconds of simulated sound and drawing, checked sample-exact; the chunking is already
    # as coarse as the 2 ms phase gate allows (diet item 2).
    "tests/test_agents_voices.py::*": "renders seconds of audio against a 2 ms phase gate",
    "tests/test_agents_rhythm.py::*": "10-30 s of rate changes at 60-144 fps, sample-exact",
    "tests/test_sound_budget.py::test_a_chord_over_a_full_budget*": "fills the voice budget",
    "tests/test_sound_fx.py::*limiter_keeps_8*": "renders 8 stacked chords through the limiter",
    "tests/test_sound_fx.py::*never_clicks": "renders a long effect change, sample-exact",
    "tests/test_sound_fx.py::*chorus_and_flanger_sweep*": "renders whole LFO sweeps",
    "tests/test_sound_bind.py::*": "renders a bound instrument's sound offline, 1-3 s of audio",
    "tests/test_sound_drums.py::*100_hits*": "100 drum hits rendered per case",
    "tests/test_sound_dsp.py::*every_waveform_and_filter*": "renders every waveform and filter",
    "tests/test_sound_engine.py::*unknown_kind*": "renders each engine voice slot",
    # Real time, by design.
    "tests/test_agents_minds.py::*thinks_for_2_s*": "a mind thinking for 2 s of real time",
    "tests/test_sound_fx.py::*seqlock_is_never_read_torn": "threads race for a fixed time",
    "tests/test_video.py::*pinned_clock*": "decodes real video through a pinned clock",
    # A fresh Python on purpose: the thing under test is the import or the process state.
    "tests/test_typecheck.py::*": "fresh interpreters, one per spelling of the flag",
    "tests/test_sound_offline_reset.py::*": "the reset is compared with a fresh process",
    "tests/test_sound_player.py::*no_pool_before*": "fresh interpreter: no pool before a load",
    "tests/test_sound_instrument.py::*import_kiln_loads_neither*": "fresh interpreter: imports",
    "tests/test_sound_instrument.py::*star_import*": "fresh interpreter: what a star import loads",
    "tests/test_sound_instrument.py::*without_the_sound_extra*": "fresh interpreter, no extra",
    "tests/test_video.py::*import_kiln_loads_no_av*": "fresh interpreter: av is not imported",
    # Reads every source file once.
    "tests/test_mentions.py::*": "scans every source and doc file",
}
