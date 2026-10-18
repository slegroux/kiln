"""A one-minute melodic techno track, played live with visuals that move on its beat.

32 bars at 122 BPM in A minor: a driven kick with a long rumble, off-beat hats, a clap
on 2 and 4, open hats and a ride; a rolling bass; a hypnotic arpeggio whose filter
opens over the whole track; dark pads on Am, F, C and G; noise risers. The sections:

    intro 4 bars | build 8 | breakdown 4 | drop 12 | outro 4

Everything that plays on the grid is in the `kiln.Sequencer`: each part gets one long
line of steps, the whole track, built section by section, so the arrangement is just
the patterns. The pads get one long line of `chords`, and the slow moves (the
arpeggio's filter, the risers, the levels of each section) are `ramp`s placed on their
bars with `at_bar`, so every change lands on its sample.

Every frame the sketch draws:

- the kick: a core that thumps on every kick heard (`heard()`) and fades through the beat;
- the spectrum, as rays around it (`kiln.master.spectrum`);
- the arpeggio, as it plays: a ring of the bar's 16 steps filling in as `heard()` reports
  each note, its height the pitch, the last one lit, glowing brighter as its filter opens;
- the arrangement along the bottom, with the playhead.

Live, the track loops. Press space to stop it or start again from the top.

    --render out.mp3   renders the track offline to a file (.mp3 or .wav), no window
    --frames N         renders N frames silently, then exits (tests)

Needs the sound extra: pip install "kiln-gl[sound]" (and soundfile for --render to MP3).

Run: uv run python examples/19_melodic_techno.py [--render out.mp3] [--frames N]
"""

import math
import os
import sys

import numpy as np

if "--render" in sys.argv:  # a render plays to a file: never open the audio device
    os.environ["KILN_AUDIO"] = "offline"

from _common import run_example

import kiln

BPM = 122.0
SR = 48000
STEPS_PER_BAR = 16
STEP_S = 60.0 / BPM / 4  # a 16th note: 123 ms
TAIL_S = 1.5  # after the last bar, the reverb and delay ring out
# The mix is raised this much into the master limiter (at its -1 dBFS ceiling), so the
# kicks reach it: each one turns the whole mix down a few dB and it comes straight back
# (release 0.1 s), the pump of the genre.
GAIN_DB = 13.5

# The track: (section, bars). 32 bars at 122 BPM is 62.9 s.
ARRANGEMENT = [("intro", 4), ("build", 8), ("breakdown", 4), ("drop", 12), ("outro", 4)]
PARTS = ("kick", "hat", "open_hat", "clap", "ride", "bass", "arp", "pad", "riser")

# i - VI - III - VII in A minor, two bars each: (bass root, arpeggio tones, pad voicing),
# as MIDI notes (A4 = 69).
CHORDS = [
    ("Am", 33, [57, 60, 64, 69], [57, 60, 64, 67]),  # A1 | A3 C4 E4 A4 | A3 C4 E4 G4
    ("F", 29, [53, 57, 60, 65], [53, 57, 60, 64]),  # F1 | F3 A3 C4 F4 | F3 A3 C4 E4
    ("C", 36, [55, 60, 64, 67], [55, 60, 64, 71]),  # C2 | G3 C4 E4 G4 | G3 C4 E4 B4
    ("G", 31, [55, 59, 62, 67], [55, 59, 62, 65]),  # G1 | G3 B3 D4 G4 | G3 B3 D4 F4
]
# The arpeggio cycles six chord tones against a 16-step bar, so it lands differently on
# every beat (the hypnotic part); the 7th and 15th 16ths of each bar (indices 6 and 14)
# jump an octave.
ARP_FIGURE = [0, 2, 3, 1, 3, 2]
ARP_JUMPS = (6, 14)

FOUR = "x...x...x...x..."
OFF = "..x...x...x...x."
REST = "." * STEPS_PER_BAR

# Slow moves, per section: (part, control, start, end, first bar, bars), bars counted
# from the section's start; bars None holds a level to the section's end. The
# arpeggio's filter opens across build, breakdown and drop.
AUTOMATION = {
    "build": [
        ("arp", "cutoff", 250.0, 1100.0, 0, 8),
        ("riser", "cutoff", 300.0, 7000.0, 6, 2),
        ("riser", "volume", 0.0, 0.32, 6, 2),
    ],
    "breakdown": [
        ("arp", "cutoff", 1100.0, 2400.0, 0, 4),
        ("arp", "volume", 0.7, 0.7, 0, None),  # the breakdown: everything a step back
        ("pad", "volume", 0.17, 0.17, 0, None),
        ("riser", "cutoff", 300.0, 9000.0, 2, 2),
        ("riser", "volume", 0.0, 0.28, 2, 2),
    ],
    "drop": [
        ("arp", "cutoff", 2400.0, 4200.0, 0, 12),
        ("arp", "volume", 0.9, 0.9, 0, None),
        ("pad", "volume", 0.16, 0.16, 0, None),
    ],
    "outro": [("arp", "cutoff", 4200.0, 300.0, 0, 2)],
}


def make_instruments() -> dict:
    """The band: drums, a rolling bass, the arpeggio, pads and a noise riser."""
    kick = kiln.Kick()
    kick.tune, kick.drop, kick.drop_time = 47.0, 3.5, 0.035  # a fast, deep drop: 909 punch
    kick.decay, kick.click, kick.tone, kick.drive = 0.9, 0.35, 0.55, 0.45
    kick.fx = [kiln.Reverb(size=0.5, decay=1.4, damping=0.9, mix=0.2)]  # the dark rumble
    kick.volume = 0.8

    hat = kiln.HiHat()
    hat.volume = 0.35
    open_hat = kiln.HiHat(open=True)
    open_hat.decay, open_hat.volume = 0.35, 0.3
    clap = kiln.Clap()
    clap.decay, clap.volume = 0.35, 0.35
    clap.fx = [kiln.Reverb(size=0.6, decay=1.2, damping=0.4, mix=0.2)]
    ride = kiln.Cymbal(polyphony=2)  # two hits ring at once: a wash
    ride.decay, ride.tone, ride.volume = 2.0, 0.7, 0.15

    # The rolling bass: two detuned saws and a sub through the ladder, a plucked filter.
    bass = kiln.Synth(polyphony=1)
    bass.osc1_wave, bass.osc2_wave, bass.osc2_level, bass.detune = "saw", "saw", 0.5, 6.0
    bass.sub_level = 0.35
    bass.filter_type, bass.cutoff, bass.resonance, bass.drive = "ladder", 900.0, 0.4, 0.6
    bass.filter_env_amount, bass.filter_decay, bass.filter_sustain = 0.6, 0.12, 0.2
    bass.attack, bass.decay, bass.sustain, bass.release = 0.002, 0.18, 0.45, 0.06
    bass.volume = 1.0

    # The arpeggio: Moog-like, a resonant ladder with a short pluck, into a ping-pong
    # delay three 16ths long (a dotted eighth).
    arp = kiln.Synth(polyphony=3)
    arp.osc1_wave, arp.osc2_wave, arp.osc2_level, arp.detune = "saw", "saw", 0.6, -8.0
    arp.filter_type, arp.cutoff, arp.resonance, arp.drive = "ladder", 250.0, 0.55, 0.4
    arp.filter_env_amount, arp.filter_decay, arp.filter_sustain = 1.5, 0.15, 0.1
    arp.attack, arp.decay, arp.sustain, arp.release = 0.002, 0.25, 0.3, 0.15
    arp.fx = [
        kiln.Delay(time=3 * STEP_S, feedback=0.45, tone=0.5, ping_pong=True, mix=0.3),
        kiln.Reverb(size=0.7, decay=2.5, damping=0.5, mix=0.15),
    ]
    arp.volume = 0.9

    # Dark pads: four voices, sevenths kept above the bass's octaves, slow in and slow
    # out, a slow wobble in the filter, a plate. They sit under the arpeggio. Eight
    # voices: a chord's release rings on while the next one starts.
    pad = kiln.Synth(polyphony=8)
    pad.osc1_wave, pad.osc2_wave, pad.detune = "saw", "saw", 9.0
    pad.filter_type, pad.cutoff, pad.resonance = "ladder", 700.0, 0.2
    pad.lfo_rate, pad.lfo_to_cutoff = 0.15, 0.4
    pad.attack, pad.decay, pad.sustain, pad.release = 1.0, 1.0, 0.8, 2.5
    pad.fx = [kiln.Reverb(size=0.85, decay=4.0, damping=0.5, mix=0.35)]
    pad.volume = 0.17

    # The riser: noise through a resonant band-pass that sweeps up (a ramp).
    riser = kiln.Synth(polyphony=1)
    riser.osc1_level, riser.osc2_level, riser.noise_level = 0.0, 0.0, 1.0
    riser.filter_type, riser.cutoff, riser.resonance = "bp", 300.0, 0.6
    riser.attack, riser.sustain, riser.release = 0.3, 1.0, 0.4
    riser.fx = [kiln.Reverb(size=0.8, decay=3.0, damping=0.3, mix=0.3)]
    riser.volume = 0.0

    return dict(
        kick=kick,
        hat=hat,
        open_hat=open_hat,
        clap=clap,
        ride=ride,
        bass=bass,
        arp=arp,
        pad=pad,
        riser=riser,
    )


def drum_bar(part: str, section: str, bar: int) -> str:
    """One bar of a drum's steps in ``section`` (``bar`` counts from its start)."""
    if part == "kick":
        if section == "build" and bar == 7:
            return "x...x..........."  # the kick drops out under the riser
        return FOUR if section in ("intro", "build", "drop", "outro") else REST
    if part == "hat":
        if section == "build" and bar >= 4 or section == "drop":
            return ".xx..xx..xx..xx." if section == "build" else ".x.x.x.x.x.x.x.X"
        return OFF if section in ("intro", "build", "outro") else REST
    if part == "open_hat":
        if section == "drop":
            return OFF  # each closed hat a 16th later chokes it: "tss-t"
        return "..............x." if section == "build" and bar >= 4 else REST
    if part == "clap":
        playing = section == "drop" or section == "build" and bar >= 2
        return "....x.......x..." if playing or section == "outro" and bar < 2 else REST
    if part == "ride":
        playing = section == "drop" or section == "outro" and bar < 2
        return "x.X.x.X.x.X.x.X." if playing else REST
    raise ValueError(part)


def synth_bar(part: str, section: str, bar: int, step: int) -> list:
    """One bar of a synth's notes (MIDI numbers, None, or "-" to hold); ``step`` is the
    track's step count at the bar's start, so the arpeggio's cycle runs on."""
    name, root, tones, _ = CHORDS[bar // 2 % len(CHORDS)]
    if part == "bass":
        playing = section in ("build", "drop") or section == "outro" and bar < 2
        # Rests on the beat (the kick owns it), then rolls: two roots and the octave.
        return [None, root, root, root + 12] * 4 if playing else [None] * STEPS_PER_BAR
    if part == "arp":
        if section not in ("build", "breakdown", "drop") and not (section == "outro" and bar < 2):
            return [None] * STEPS_PER_BAR
        notes = []
        for i in range(STEPS_PER_BAR):
            note = tones[ARP_FIGURE[(step + i) % len(ARP_FIGURE)]]
            notes.append(note + 12 if i in ARP_JUMPS else note)
        return notes
    if part == "riser":
        rising = section == "build" and bar == 6 or section == "breakdown" and bar == 2
        holding = section == "build" and bar == 7 or section == "breakdown" and bar == 3
        if rising:
            return [57] + ["-"] * (STEPS_PER_BAR - 1)  # one note held over two bars
        return ["-"] * STEPS_PER_BAR if holding else [None] * STEPS_PER_BAR
    raise ValueError(part)


def pad_plays(section: str, bar: int) -> bool:
    return section in ("breakdown", "drop") or section == "outro" and bar < 2


def pad_bar(section: str, bar: int) -> list:
    """One bar of the pad's chords: a chord every two bars, held ("-") through them."""
    if not pad_plays(section, bar):
        return [None] * STEPS_PER_BAR
    hold = ["-"] * (STEPS_PER_BAR - 1)
    return [CHORDS[bar // 2 % len(CHORDS)][3]] + hold if bar % 2 == 0 else ["-"] + hold


class Track:
    """The song: its instruments and a Sequencer holding every part and every move.

    Creating it raises ``kiln.master.gain`` to ``GAIN_DB``; ``close()`` gives it back.

    Args:
        arrangement: The sections to play, as (name, bars).
        parts: The parts that play; the others stay silent (for listening to one alone).
        loop: Play the arrangement again from the top when it ends (live). Offline
            renders play it once.
    """

    def __init__(self, arrangement=ARRANGEMENT, parts=PARTS, loop: bool = True):
        self.arrangement = list(arrangement)
        self.parts = set(parts)
        self.loop = loop
        self.bars = sum(bars for _, bars in self.arrangement)
        self.beats = 4 * self.bars
        self.instruments = make_instruments()
        self.gain = kiln.master.gain  # given back by close()
        kiln.master.gain = GAIN_DB
        self.seq = kiln.Sequencer(bpm=BPM)
        self.sections = []  # (name, first bar, bars)
        lines = {part: [] for part in PARTS}
        first = 0
        for name, bars in self.arrangement:
            self.sections.append((name, first, bars))
            for bar in range(bars):
                step = (first + bar) * STEPS_PER_BAR
                for part in ("kick", "hat", "open_hat", "clap", "ride"):
                    lines[part].append(drum_bar(part, name, bar))
                for part in ("bass", "arp", "riser"):
                    lines[part].extend(synth_bar(part, name, bar, step))
                lines["pad"].extend(pad_bar(name, bar))
            first += bars
        silent = [None] * (self.bars * STEPS_PER_BAR)
        for part in ("kick", "hat", "open_hat", "clap", "ride"):
            lines[part] = "".join(lines[part]) if part in self.parts else ""
            self.seq.pattern(self.instruments[part], lines[part])
        for part in ("bass", "arp", "riser"):
            if part not in self.parts:
                lines[part] = silent
            self.seq.notes(self.instruments[part], lines[part])
        if "pad" not in self.parts:
            lines["pad"] = silent
        # Held to the next chord's first sample (gate 1): the release rings over it.
        self.seq.chords(self.instruments["pad"], lines["pad"], gate=1.0)
        self.lines = lines  # what each part plays on every step, for the tests
        self.passes = 0  # times through the arrangement whose moves are scheduled

    def _schedule(self) -> None:
        """Places the next time through's moves on their bars (``ramp`` with ``at_bar``)."""
        offset = self.passes * self.bars
        for name, first, bars in self.sections:
            for part, control, start, end, at, length in AUTOMATION.get(name, []):
                if part in self.parts:
                    length = bars - at if length is None else length
                    instrument = self.instruments[part]
                    at_bar = offset + first + at
                    self.seq.ramp(instrument, control, start, end, bars=length, at_bar=at_bar)
        self.passes += 1

    def _section_at(self, bar: int):
        for name, first, bars in self.sections:
            if first <= bar < first + bars:
                return name, first, bars
        return self.sections[-1]

    def start(self) -> None:
        """Starts the track from the top."""
        self.passes = 0
        self._schedule()
        self.seq.start()

    def update(self) -> None:
        """Live and looping: schedules the moves of the next time through, a pass ahead.

        Call it once per frame; it does something once per time through.
        """
        if self.loop and self.seq.playing and self.seq.bar >= (self.passes - 1) * self.bars:
            self._schedule()

    def stop(self) -> None:
        self.seq.stop()
        self.instruments["riser"].note_off()

    def close(self) -> None:
        """Stops the track and gives the master its gain back."""
        self.stop()
        kiln.master.gain = self.gain

    @property
    def beat(self) -> float:
        """Where the track is, as heard, in beats from its start (wrapping when it loops)."""
        return self.seq.beat % self.beats if self.loop else self.seq.beat

    def section(self) -> tuple[str, int]:
        """The section being heard and the bar within it."""
        bar = min(int(self.beat // 4), self.bars - 1)
        name, first, _ = self._section_at(bar)
        return name, bar - first

    def chord(self) -> str | None:
        """The name of the pad chord being heard, or None."""
        name, bar = self.section()
        return CHORDS[bar // 2 % len(CHORDS)][0] if pad_plays(name, bar) else None


def render_track(arrangement=ARRANGEMENT, parts=PARTS, tail: float = TAIL_S) -> np.ndarray:
    """Renders the track offline, once through.

    Returns:
        A ``(frames, 2)`` float32 array at 48 kHz: the arrangement plus ``tail`` seconds.
        Step ``k`` of the track starts on sample ``round(k * 48000 * STEP_S)``, heard
        2 ms later (the master limiter's lookahead).
    """
    from kiln.sound.offline import render

    track = Track(arrangement, parts, loop=False)
    end = track.bars * STEPS_PER_BAR * STEP_S * SR
    # The sequencer schedules 0.1 s ahead: stop it after the last step is scheduled and
    # before the first step of a second time round is.
    stop_at = int(end - 8000)
    total = int(round(end + tail * SR))
    try:
        track.start()
        music = render(stop_at / SR)
        track.stop()
        audio = np.concatenate([music, render((total - stop_at) / SR)])
    finally:
        track.close()
    return audio


def save_audio(path: str, audio: np.ndarray, kbps: int = 128) -> None:
    """Writes ``audio`` (48 kHz, stereo) to ``path``: MP3 (needs soundfile) or WAV."""
    if path.lower().endswith(".wav"):
        import wave

        pcm = (np.clip(audio, -1.0, 1.0) * 32767.0).astype("<i2")
        with wave.open(path, "wb") as out:
            out.setnchannels(audio.shape[1])
            out.setsampwidth(2)
            out.setframerate(SR)
            out.writeframes(pcm.tobytes())
        return
    import soundfile  # pip install soundfile

    soundfile.write(
        path,
        audio,
        SR,
        format="MP3",
        subtype="MPEG_LAYER_III",
        bitrate_mode="CONSTANT",
        compression_level=(320 - kbps) / (320 - 32),
    )


BACKGROUND = (8, 7, 14)
N_BANDS = 96
SECTION_COLORS = {
    "intro": (70, 80, 140),
    "build": (120, 90, 190),
    "breakdown": (60, 150, 190),
    "drop": (255, 107, 82),
    "outro": (90, 70, 120),
}


class MelodicTechno(kiln.App):
    def setup(self):
        kiln.clock.target_fps = 60
        kiln.window.auto_clear = False
        self.track = Track()
        self.bands = np.zeros(N_BANDS)
        # Lows red, through amber and green, to violet highs: one colour per band.
        self.colors = np.array(
            [kiln.Color.from_hsb(8 + 180 * i / (N_BANDS - 1), 200, 255) for i in range(N_BANDS)]
        )[:, :3].astype(float)
        self.reset_hits()
        self.track.start()

    def reset_hits(self):
        """Forgets the hits heard: the track starts from the top."""
        self.kick_beat = None  # the beat of the last kick heard
        self.arp_bar = 0  # the bar the arpeggio notes below belong to
        self.arp_now = {}  # step in the bar -> pitch, of the arpeggio notes heard this bar
        self.arp_before = {}  # the same, last bar: the ring's faint outline until this bar fills it
        self.arp_step = None  # the step of the last arpeggio note heard

    def hear(self):
        """Takes what the sequencer says was heard this frame: the kick and the arpeggio."""
        track = self.track
        for hit in track.seq.heard():
            if hit.instrument is track.instruments["kick"]:
                self.kick_beat = hit.step / track.seq.steps_per_beat
            elif hit.instrument is track.instruments["arp"]:
                self.arp_to_bar(hit.step // STEPS_PER_BAR)
                self.arp_step = hit.step % STEPS_PER_BAR
                self.arp_now[self.arp_step] = hit.note
        self.arp_to_bar(track.seq.bar)  # a silent bar dims the ring; a second one clears it

    def arp_to_bar(self, bar):
        """Moves the ring on to ``bar``: last bar's notes become the outline, older ones go."""
        gap = bar - self.arp_bar
        if gap > 0:
            self.arp_before, self.arp_now = ({}, {}) if gap > 1 else (self.arp_now, {})
            self.arp_bar, self.arp_step = bar, None

    def update(self):
        self.track.update()
        self.bands = kiln.master.spectrum(N_BANDS)

    def exit(self):
        self.track.close()  # the master gain goes back to what it was

    def key_pressed(self, key):
        if key == ord(" "):
            if self.track.seq.playing:
                self.track.stop()
            else:
                self.reset_hits()
                self.track.start()

    def draw(self):
        width, height = kiln.window.size
        if kiln.clock.frame == 0:
            kiln.background(*BACKGROUND)
        kiln.blend(kiln.Blend.ALPHA)
        kiln.fill(*BACKGROUND, 70)  # a translucent wipe: what moves leaves a trail
        kiln.rect(0, 0, width, height)

        self.hear()
        track = self.track
        beat = track.beat
        section, bar = track.section()
        # The seq's own beat, which does not wrap when the track loops, as kick_beat does not.
        since_kick = track.seq.beat - self.kick_beat if self.kick_beat is not None else 1.0
        pulse = (1.0 - since_kick) ** 3 if 0.0 <= since_kick < 1.0 and track.seq.playing else 0.0
        cx, cy = width / 2, height * 0.46
        size = min(width, height)
        self.draw_rays(cx, cy, size * 0.17, size * 0.2, pulse)
        self.draw_arp(cx, cy, size * 0.33)
        self.draw_core(cx, cy, size * 0.12, pulse, section)
        self.draw_timeline(width, height)
        name = track.chord() or "-"
        with kiln.style(fill=kiln.Color(230, 230, 240)):
            kiln.text(
                f"melodic techno   122 BPM   A minor\n"
                f"{section:9s}  bar {int(beat // 4) + 1:2d}/{track.bars}  beat {int(beat) % 4 + 1}"
                f"   pad {name:2s}   arp filter {track.instruments['arp'].cutoff:4.0f} Hz",
                16,
                24,
                background=kiln.Color(*BACKGROUND),
            )

    def draw_core(self, cx, cy, radius, pulse, section):
        """The kick: a glowing core that thumps on every kick and fades through the beat."""
        r, g, b = SECTION_COLORS[section]
        kiln.blend(kiln.Blend.ADD)
        # A soft glow: many faint discs added up, brightest in the middle.
        reach = radius * (0.75 + 0.5 * pulse)
        for i in range(14):
            t = 1.0 - i / 14
            kiln.fill(r, g, b, int((6 + 16 * pulse) * (1.2 - t)))
            kiln.circle(cx, cy, reach * t)
        kiln.fill(255, 225, 190, int(90 + 165 * pulse))
        kiln.circle(cx, cy, radius * 0.18 * (1.0 + 0.8 * pulse))
        kiln.blend(kiln.Blend.ALPHA)

    def draw_rays(self, cx, cy, inner, reach, pulse):
        """The spectrum as rays around the core, lows at the top, mirrored left and right."""
        n = N_BANDS
        angles = math.pi * (np.arange(n) + 0.5) / n
        level = np.clip((self.bands - 0.3) / 0.7, 0.0, 1.0)  # the quiet floor left out
        lengths = inner + reach * level * (1.0 + 0.3 * pulse)
        alpha = 40 + 215 * level
        segments = []
        for side in (1.0, -1.0):
            dx, dy = side * np.sin(angles), -np.cos(angles)
            start = np.column_stack([cx + dx * inner, cy + dy * inner])
            end = np.column_stack([cx + dx * lengths, cy + dy * lengths])
            segments.append((start, end, np.column_stack([self.colors, alpha])))
        kiln.stroke(width=3)
        kiln.blend(kiln.Blend.ADD)
        for start, end, colors in segments:
            kiln.lines(start, end, colors)
        kiln.blend(kiln.Blend.ALPHA)

    def draw_arp(self, cx, cy, radius):
        """The bar's 16 arpeggio steps round a ring; pitch is height, the heard step lit."""
        opening = kiln.map(self.track.instruments["arp"].cutoff, 250, 4200, 0.0, 1.0, clamp=True)
        points = []
        for i in range(STEPS_PER_BAR):
            note = self.arp_now.get(i, self.arp_before.get(i))
            angle = 2 * math.pi * i / STEPS_PER_BAR - math.pi / 2
            if note is None:
                points.append(None)
                continue
            r = radius * (0.85 + 0.012 * (note - 57))
            points.append((cx + r * math.cos(angle), cy + r * math.sin(angle), i))
        # Faint guide ring, then the line through the bar's notes, then the notes.
        kiln.fill(None)
        kiln.stroke(width=1)
        kiln.stroke(255, 255, 255, 18)
        kiln.circle(cx, cy, radius * 0.85)
        kiln.stroke(None)
        heard = self.arp_step if self.arp_step is not None else -1
        # Ice blue on dark, blended normally (not added), so the lit note keeps its
        # colour instead of burning white; the filter's opening brightens it.
        glow = int(70 + 150 * opening)
        kiln.stroke(width=2)
        played = [p for p in points if p is not None and p[2] <= heard and p[2] in self.arp_now]
        for a, b in zip(played, played[1:], strict=False):
            kiln.fill(110, 190, 255, int(40 + 110 * opening))
            kiln.line(a[0], a[1], b[0], b[1])
        for p in points:
            if p is None:
                continue
            x, y, i = p
            if i == heard:
                kiln.fill(90, 170, 255, glow // 3)
                kiln.circle(x, y, 20 + 14 * opening)
                kiln.fill(150, 210, 255, glow)
                kiln.circle(x, y, 10 + 4 * opening)
                kiln.fill(235, 245, 255, 230)
                kiln.circle(x, y, 4)
            elif i in self.arp_now:
                kiln.fill(110, 190, 255, int(80 + 120 * opening))
                kiln.circle(x, y, 4.5)
            else:
                kiln.fill(255, 255, 255, 40)
                kiln.circle(x, y, 3)

    def draw_timeline(self, width, height):
        """The arrangement, a block per section, with the playhead."""
        track = self.track
        x0, y, w, h = 40, height - 46, width - 80, 14
        for name, first, bars in track.sections:
            x = x0 + w * first / track.bars
            kiln.fill(*SECTION_COLORS[name], 110)
            kiln.rect(x + 1, y, w * bars / track.bars - 2, h)
            kiln.fill(230, 230, 240)
            kiln.text(name, x + 4, y + h + 14)
        head = x0 + w * track.beat / track.beats
        kiln.fill(255, 255, 255)
        kiln.rect(head - 1, y - 6, 3, h + 12)


if __name__ == "__main__":
    if "--render" in sys.argv:
        path = sys.argv[sys.argv.index("--render") + 1]
        audio = render_track()
        save_audio(path, audio)
        print(f"{path}: {len(audio) / SR:.1f} s")
    else:
        if "--frames" in sys.argv:
            kiln.master.volume = 0.0  # a scripted run: play silently
        run_example(MelodicTechno(), 1280, 800, "melodic techno")
