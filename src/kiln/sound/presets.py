"""Synth presets in the style of the classic analog synths: ``kiln.Synth(preset="mono_bass")``.

``PRESETS`` maps each name to a one-line description; ``SETTINGS`` holds each preset's
plain parameter set: Synth settings by name, plus ``polyphony`` and, for the chorused ones,
``chorus`` (the ``kiln.Chorus`` arguments). The names are generic; the descriptions say
which instrument each is in the style of. Built from the instruments' manuals and published
patch sheets, then tuned by ear.

Unison costs voices: a note at ``unison`` N takes N voices of the instrument's 16, so the
unison presets say how many notes they hold.
"""

SETTINGS: dict[str, dict] = {
    # --- In the style of the Minimoog: three oscillators into the ladder, mono --------------
    "mono_bass": dict(
        volume=0.9,
        polyphony=1,
        osc1_wave="saw",
        osc2_wave="saw",
        osc3_wave="pulse",
        osc2_octave=0,
        osc3_octave=-1,
        detune=6.0,
        osc3_detune=-4.0,
        osc1_level=1.0,
        osc2_level=0.85,
        osc3_level=0.7,
        pulse_width=0.4,
        filter_type="ladder",
        cutoff=260.0,
        resonance=0.3,
        drive=0.55,
        keytrack=0.3,
        filter_env_amount=3.4,
        filter_attack=0.002,
        filter_decay=0.26,
        filter_sustain=0.12,
        filter_release=0.1,
        attack=0.002,
        decay=0.4,
        sustain=0.85,
        release=0.08,
        glide=0.03,
        drift=4.0,
    ),  # fmt: skip
    "mono_lead": dict(
        volume=0.8,
        polyphony=1,
        osc1_wave="saw",
        osc2_wave="tri_saw",
        osc3_wave="triangle",
        osc1_octave=0,
        osc2_octave=1,
        detune=5.0,
        osc2_level=0.6,
        osc3_level=0.0,
        osc3_track=False,
        osc3_octave=1,
        osc3_detune=-500.0,
        osc3_to_pitch=0.18,
        filter_type="ladder",
        cutoff=900.0,
        resonance=0.55,
        drive=0.6,
        keytrack=0.6,
        filter_env_amount=2.4,
        filter_attack=0.03,
        filter_decay=0.5,
        filter_sustain=0.45,
        filter_release=0.3,
        attack=0.01,
        decay=0.3,
        sustain=0.9,
        release=0.25,
        glide=0.07,
        drift=5.0,
    ),  # fmt: skip
    # --- In the style of the Juno-60: one DCO (saw+pulse, sub), HPF, OTA filter, chorus ------
    "chorus_pad": dict(
        polyphony=6,
        osc1_wave="saw+pulse",
        osc2_level=0.0,
        sub_level=0.45,
        noise_level=0.02,
        pulse_width=0.4,
        lfo_rate=0.45,
        lfo_to_pwm=0.15,
        drift=2.0,
        highpass=110.0,
        filter_type="lp24",
        cutoff=1700.0,
        resonance=0.2,
        keytrack=0.4,
        filter_env_amount=0.8,
        filter_attack=0.6,
        filter_decay=1.6,
        filter_sustain=0.6,
        filter_release=1.5,
        attack=0.5,
        decay=1.2,
        sustain=0.85,
        release=1.6,
        tolerance=0.2,
        chorus=dict(rate=0.863, depth=1.0, mix=0.5),
    ),  # fmt: skip
    "pwm_strings": dict(
        polyphony=6,
        osc1_wave="pulse",
        osc2_level=0.0,
        sub_level=0.0,
        pulse_width=0.5,
        lfo_shape="triangle",
        lfo_rate=0.7,
        lfo_to_pwm=0.38,
        drift=2.0,
        highpass=240.0,
        filter_type="lp24",
        cutoff=3800.0,
        resonance=0.08,
        keytrack=0.5,
        amp_source="filter",
        filter_env_amount=0.6,
        filter_attack=0.3,
        filter_decay=1.0,
        filter_sustain=0.9,
        filter_release=0.9,
        tolerance=0.25,
        chorus=dict(rate=0.513, depth=1.0, mix=0.5),
    ),  # fmt: skip
    # --- In the style of the Prophet-5: hard sync, Poly-Mod, OTA filter ---------------------
    "sync_lead": dict(
        volume=0.8,
        polyphony=4,
        osc1_wave="saw",
        osc2_wave="pulse",
        sync=True,
        osc1_octave=1,
        osc2_level=0.35,
        pulse_width=0.3,
        detune=0.0,
        filter_env_to_osc1=19.0,
        filter_type="lp24",
        cutoff=2600.0,
        resonance=0.25,
        drive=0.35,
        keytrack=0.5,
        filter_env_amount=1.4,
        filter_attack=0.0,
        filter_decay=0.7,
        filter_sustain=0.15,
        filter_release=0.3,
        lfo_rate=5.5,
        lfo_to_pitch=0.08,
        attack=0.004,
        decay=0.4,
        sustain=0.85,
        release=0.3,
        glide=0.0,
        tolerance=0.2,
    ),  # fmt: skip
    "polymod_bell": dict(
        polyphony=6,
        osc1_wave="triangle",
        osc2_wave="sine",
        osc2_octave=1,
        detune=386.0,
        osc2_level=0.0,
        osc2_to_osc1=11.0,
        osc2_to_cutoff=0.6,
        filter_env_to_osc1=2.0,
        filter_type="lp24",
        cutoff=5200.0,
        resonance=0.1,
        keytrack=0.7,
        filter_env_amount=1.2,
        filter_attack=0.0,
        filter_decay=1.1,
        filter_sustain=0.0,
        filter_release=1.2,
        attack=0.001,
        decay=2.4,
        sustain=0.0,
        release=1.8,
        drift=1.0,
        tolerance=0.3,
    ),  # fmt: skip
    # --- In the style of the OB-X / OB-Xa: detuned saws into the 12 dB SEM-style filter -----
    "brass_stack": dict(
        volume=0.35,
        polyphony=8,
        osc1_wave="saw",
        osc2_wave="saw",
        detune=9.0,
        osc2_level=1.0,
        filter_type="lp",
        cutoff=420.0,
        resonance=0.25,
        drive=0.45,
        keytrack=0.5,
        filter_env_amount=3.6,
        filter_attack=0.09,
        filter_decay=0.55,
        filter_sustain=0.5,
        filter_release=0.35,
        attack=0.05,
        decay=0.4,
        sustain=0.9,
        release=0.35,
        unison=2,
        unison_detune=10.0,
        unison_spread=0.5,
        tolerance=0.5,
        drift=4.0,
    ),  # fmt: skip
    "wide_pad": dict(
        volume=0.3,
        polyphony=4,
        osc1_wave="saw",
        osc2_wave="pulse",
        detune=-6.0,
        osc2_level=0.8,
        pulse_width=0.42,
        lfo_shape="triangle",
        lfo_rate=0.25,
        lfo_to_cutoff=0.25,
        lfo_to_pwm=0.08,
        filter_type="lp",
        cutoff=1300.0,
        resonance=0.3,
        keytrack=0.3,
        filter_env_amount=1.2,
        filter_attack=1.2,
        filter_decay=2.0,
        filter_sustain=0.6,
        filter_release=1.8,
        attack=0.9,
        decay=1.5,
        sustain=0.9,
        release=2.2,
        unison=4,
        unison_detune=22.0,
        unison_spread=0.9,
        tolerance=0.6,
        drift=5.0,
    ),  # fmt: skip
}

PRESETS: dict[str, str] = {
    "mono_bass": "A punchy mono bass in the style of the Minimoog: three oscillators "
    "(osc3 a pulse an octave down) into the driven ladder, a snappy filter envelope.",
    "mono_lead": "A singing mono lead with glide in the style of the Minimoog: saw and "
    "shark-fin an octave up, resonant ladder, osc3 free-running as vibrato.",
    "chorus_pad": "A warm chorused pad in the style of the Juno-60: one saw+pulse DCO with "
    "sub, slow PWM, HPF, the OTA low-pass and chorus II.",
    "pwm_strings": "PWM strings in the style of the Juno-60: a pulse swept by a triangle LFO, "
    "HPF, the shared ENV on amp and filter, chorus I.",
    "sync_lead": "A tearing sync lead in the style of the Prophet-5: osc A synced to B and "
    "swept by the filter envelope (Poly-Mod to Freq A).",
    "polymod_bell": "A metallic Poly-Mod bell in the style of the Prophet-5: osc B an "
    "inharmonic tenth up modulating osc A's pitch and the cutoff, a long decay.",
    "brass_stack": "Poly brass in the style of the OB-X: detuned saws into the 12 dB "
    "state-variable filter with a slow-attack envelope; unison 2, so 8 notes.",
    "wide_pad": "A huge detuned pad in the style of the OB-Xa: saw and pulse, unison 4 "
    "spread wide with voice-card tolerance; 4 notes at most.",
}


def settings(name: str) -> dict:
    """A copy of preset ``name``'s settings (see ``SETTINGS``).

    Raises:
        ValueError: An unknown preset.
    """
    if name not in SETTINGS:
        raise ValueError(f"preset is one of {', '.join(SETTINGS)}; got {name!r}")
    found = dict(SETTINGS[name])
    if "chorus" in found:
        found["chorus"] = dict(found["chorus"])
    return found
