"""The tests that may take over ``LIMIT`` (1.5 s) without being marked ``slow``.

The creep guard (``tests/_slow_report.py``) names every other one, and fails the run. Keys
are ``fnmatch`` patterns on the test's node id. Name a test or a parametrized family, never
a whole file: a file-wide entry hides the next slow test in it. Add an entry only when the
time is the point of the test; otherwise speed the test up, or mark it ``slow``. Seeded
2026-10-17 from runs of the gate's selection (6 workers), and completed 2026-10-31 from the
nine gate logs before it: a test near the limit moves in and out with the load.
"""

ALLOWED: dict[str, str] = {
    # Numba compiles an Agent class on first use (1-17 s each, more cold): that is what these
    # test, and a smaller class would test less. Named by test family, measured 2026-10-17
    # (warm cache, 6 workers): a new slow test in these files is named, not hidden.
    "tests/test_agents_class_cache.py::*cache_cold_misses*": "fresh Pythons compile a class",
    "tests/test_agents_class_cache.py::*parallel_function*": "fresh Pythons and a parallel kernel",
    "tests/test_agents_class_cache.py::*two_threads_running*": "two threads share compiled cores",
    "tests/test_agents_class_cache.py::*import_and_class_load*": "a fresh Python imports and loads",
    "tests/test_agents_class_cache.py::*a_cell_numba*": "a class from a cell is compiled uncached",
    "tests/test_agents_class_cache.py::test_a_warm_first_step_is_fast": "two fresh Pythons, timed",
    "tests/test_agents_class_tree.py::*the_cache_holds_a_tree*": "compiles a tree class",
    "tests/test_agents_class_tree.py::*random_trees_match*": "compiles random trees",
    "tests/test_agents_class_tree.py::*overlay_of_a_tree*": "compiles a tree of over 31 nodes",
    "tests/test_agents_class_tree.py::*newcomers_mistakes*": "compiles to reach the message",
    "tests/test_agents_class_tree.py::*kill_and_a_spawn*": "compiles a class",
    "tests/test_agents_fields.py::*a_current_runs_as_the_look_dev_water*": "compiles a Field",
    "tests/test_agents_brains.py::*generations_of_brains*": "trains generations in compiled code",
    "tests/test_agents_class_steer.py::*wrong_steering_argument*": "compiles a class per case",
    "tests/test_agents_class.py::test_steering_flock_on_all_cores_is_the_flock_on_one": (
        "compiles the steering kernels cold, 2 s on the first run after a change to the agents "
        "code, 0.04 s warm"
    ),
    "tests/test_agents_class_runtime.py::*many_fields*": "compiles wide Field classes",
    "tests/test_agents_class_runtime.py::*no_call_numba_must_inline*": "compiles a class",
    "tests/test_agents_class_runtime.py::*calls_count*": "compiles a class",
    # 1-6 s on the first run after a change to the agents code, 0.1 s warm (gate logs 2026-10).
    "tests/test_agents_class_random.py::*random_edge_cases*": "compiles a class per case",
    "tests/test_agents_class_runtime.py::*run_leaves_pythons_random_alone*": "compiles a class",
    "tests/test_agents_class_random.py::*random_draws_run_on_3_threads*": "compiles, 3 threads",
    "tests/test_agents_class_steer.py::*compiled_kernel_calls_no_steering*": "compiles a class",
    "tests/test_agents_class_errors.py::*mistake_gets_kilns_message*": "compiles a class per case",
    "tests/test_agents_steer_more.py::*contain_keeps_wanderers*": "compiles a steering class",
    "tests/test_agents_claude.py::*cli_folder*": "starts and kills a real child process",
    # Seconds of simulated sound and drawing, checked sample-exact; the chunking is already
    # as coarse as the 2 ms phase gate allows (diet item 2).
    "tests/test_agents_voices.py::*foreground*": "seconds of audio against a 2 ms phase gate",
    "tests/test_agents_voices.py::*recording_that_renders*": "renders a recording, rhythm",
    "tests/test_agents_voices.py::*budget*": "renders seconds of voices against the budget",
    "tests/test_agents_voices.py::*bank_*": "renders seconds of bank partials, sample-exact",
    "tests/test_agents_rhythm.py::*breathes_in_phase*": "10-30 s of rate changes at 60-144 fps",
    "tests/test_agents_rhythm.py::*load_numba_only*": "a fresh interpreter: what loads numba",
    "tests/test_sound_budget.py::test_a_chord_over_a_full_budget*": "fills the voice budget",
    "tests/test_sound_fx.py::*limiter_keeps_8*": "renders 8 stacked chords through the limiter",
    "tests/test_sound_fx.py::*never_clicks": "renders a long effect change, sample-exact",
    "tests/test_sound_fx.py::*chorus_and_flanger_sweep*": "renders whole LFO sweeps",
    "tests/test_sound_drums.py::*100_hits*": "100 drum hits rendered per case",
    "tests/test_sound_dsp.py::*every_waveform_and_filter*": "renders every waveform and filter",
    "tests/test_sound_engine.py::*unknown_kind*": "renders each engine voice slot",
    # Seconds of audio rendered and analysed (spectra, aliasing floors, golden patches): the
    # length of the render is what the test measures. Measured 2026-10-31 (gate logs, 6 workers).
    "tests/test_sound_classic.py::*alias_floor*": "renders each sync waveform, measures aliasing",
    "tests/test_sound_classic.py::*matches_its_golden*": "renders a patch against its golden",
    "tests/test_sound_classic.py::*tolerance_is_seeded*": "renders many seeded notes",
    "tests/test_sound_drums.py::*metallic_bank_aliases*": "renders a metallic bank and a spectrum",
    "tests/test_sound_fx.py::test_the_reverb_is_not_metallic": "renders a long reverb tail",
    "tests/test_sound_fx.py::*delay_echoes_at_time*": "renders echoes to the last repeat",
    "tests/test_sound_fx.py::*phaser_notches_move*": "renders a full LFO sweep and its spectra",
    "tests/test_sound_classic.py::*lp24_self_oscillates*": "renders a self-oscillating filter",
    "tests/test_sound_classic.py::*amp_source_filter_runs*": "renders the amp on the filter env",
    "tests/test_sound_dsp.py::*4khz_saw_and_pulse_aliases*": "renders and measures aliasing",
    "tests/test_sound_offline_reset.py::test_reset_keeps_the_function_table_and_settings": (
        "renders before and after a reset, and compares the whole block"
    ),
    "tests/test_juno.py::test_dco_ramp_falls_and_does_not_drift": "seconds of DCO, drift measured",
    "tests/test_juno.py::test_dco_pulse_width_runs_from_square_to_095": "renders the width sweep",
    "tests/test_juno.py::test_dco_sub_level_is_25_db_over_the_saw": "renders a spectrum of the DCO",
    "tests/test_juno.py::test_ir3109_sings_a_bounded_sine_at_the_cutoff_in_the_voice": (
        "renders a self-oscillating filter long enough to settle"
    ),
    "tests/test_faceplate.py::test_the_sfc60_plays_every_velocity_at_the_same_level": (
        "plays every velocity of the faceplate's keyboard through the synth"
    ),
    "tests/test_agents_voices.py::*salient_agent_and_keeps_it_on_a_tie": (
        "seconds of audio against a 2 ms phase gate"
    ),
    "tests/test_agents_voices.py::*noise_on_the_heard_clock*": "seconds of audio, 2 ms gate",
    "tests/test_agents_voices.py::*one_call_is_one_note_and_one_inbox_row*": (
        "seconds of audio against a 2 ms phase gate"
    ),
    "tests/test_agents_voices.py::*analog_voice_plays_the_rule_on_every_sample*": (
        "seconds of audio against a 2 ms phase gate"
    ),
    # Compiles a class (the cache is warm, but the first step of each case still runs it).
    "tests/test_agents_class_runtime.py::*hoisted_read_falls_back*": "compiles a class per case",
    "tests/test_agents_class_runtime.py::*call_numba_can_not_inline*": "compiles a class",
    "tests/test_agents_class_errors.py::*loop_local_set*": "compiles a class per case",
    "tests/test_agents_class_runtime.py::*drift_in_a_step_is_the_flow*": "compiles a class",
    # A notebook cell's real hook, and a fresh process for the typecheck, are the point.
    "tests/test_docs_render_order.py::*installs_the_reset_hook_once": "runs the page's real hook",
    "tests/test_docs_render_order.py::*hook_zeroes_the_clock*": "runs the page's real hook",
    "tests/test_typecheck.py::*wrong_argument_type_names_the_parameter": "a fresh interpreter",
    "tests/test_midi.py::*import_kiln_does_not_load_rtmidi": "a fresh interpreter: imports",
    "tests/test_agents_class_tree.py::*one_core_all_cores_and_debug_agree": "compiles three modes",
    "tests/test_typecheck.py::test_numpy_numbers_and_number_parameters_pass_as_numbers": (
        "a fresh interpreter"
    ),
    "tests/test_texture.py::*save_warns_and_returns_false*": "the first image save in a process",
    # Real time, by design.
    "tests/test_agents_minds.py::*thinks_for_2_s*": "a mind thinking for 2 s of real time",
    "tests/test_sound_fx.py::*seqlock_is_never_read_torn": "threads race for a fixed time",
    "tests/test_video.py::*pinned_clock*": "decodes real video through a pinned clock",
    "tests/test_video.py::test_live_reads_never_wait_for_a_slow_decoder": "2.5 s of real time:"
    " a scaled decoder is not behind the clock, and a one-frame wait would pass",
    # A fresh Python on purpose: the thing under test is the import or the process state.
    "tests/test_typecheck.py::*flag_takes_true*": "fresh interpreters, one per spelling",
    "tests/test_sound_offline_reset.py::*fresh_process*": "compared with a fresh process",
    "tests/test_sound_offline_reset.py::*byte_identical*": "renders after a reset, sample-exact",
    "tests/test_sound_player.py::*no_pool_before*": "fresh interpreter: no pool before a load",
    "tests/test_sound_instrument.py::*import_kiln_loads_neither*": "fresh interpreter: imports",
    "tests/test_sound_instrument.py::*star_import*": "fresh interpreter: what a star import loads",
    "tests/test_sound_instrument.py::*without_the_sound_extra*": "fresh interpreter, no extra",
    "tests/test_video.py::*import_kiln_loads_no_av*": "fresh interpreter: av is not imported",
}
