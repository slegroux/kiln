"""A one-minute melodic techno track, played live with visuals that move on its beat.

32 bars at 122 BPM in A minor: a driven kick with a long rumble, off-beat hats, a clap
on 2 and 4, open hats and a ride; a rolling bass; a hypnotic arpeggio whose filter
opens over the whole track; dark pads on Am, F, C and G; noise risers. The sections:

    intro 4 bars | build 8 | breakdown 4 | drop 12 | outro 4

Everything that plays on the grid is in the `kiln.Sequencer`: each part gets one long
line of steps, the whole track, built section by section, so the arrangement is just
the patterns. The slow moves (the arpeggio's filter, the risers) are `ramp`s, and the
pad chords are played by `Track.conduct`, called once per frame, which reads
where the music is from the sequencer's clock.

Every frame the sketch draws:

- the kick: a core that thumps on every kick and fades through the beat (`1 - phase`);
- the spectrum, as rays around it (`kiln.get_spectrum`);
- the arpeggio, as it plays: a ring of the bar's 16 steps, each note's height its pitch,
  the step being heard lit, and glowing brighter as its filter opens;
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

import kiln

BPM = 122.0
SR = 48000
STEPS_PER_BAR = 16
STEP_S = 60.0 / BPM / 4  # a 16th note: 123 ms
TAIL_S = 1.5  # after the last bar, the reverb and delay ring out
# The master limiter's ceiling, set where the kicks reach it: each kick turns the whole
# mix down a few dB and it comes straight back (release 0.1 s), the pump of the genre.
CEILING_DB = -14.5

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
# every beat (the hypnotic part); steps 6 and 14 of each bar jump an octave.
ARP_FIGURE = [0, 2, 3, 1, 3, 2]
ARP_JUMPS = (6, 14)

FOUR = "x...x...x...x..."
OFF = "..x...x...x...x."
REST = "." * STEPS_PER_BAR

# Slow moves, per section: (part, control, start, end, first bar, bars), bars counted
# from the section's start. The arpeggio's filter opens across build, breakdown and drop.
AUTOMATION = {
    "build": [
        ("arp", "cutoff", 250.0, 1100.0, 0, 8),
        ("riser", "cutoff", 300.0, 7000.0, 6, 2),
        ("riser", "volume", 0.0, 0.32, 6, 2),
    ],
    "breakdown": [
        ("arp", "cutoff", 1100.0, 2400.0, 0, 4),
        ("arp", "volume", 0.7, 0.7, 0, 1 / 64),  # the breakdown: everything a step back
        ("pad", "volume", 0.17, 0.17, 0, 1 / 64),
        ("riser", "cutoff", 300.0, 9000.0, 2, 2),
        ("riser", "volume", 0.0, 0.28, 2, 2),
    ],
    "drop": [
        ("arp", "cutoff", 2400.0, 4200.0, 0, 12),
        ("arp", "volume", 0.9, 0.9, 0, 1 / 64),
        ("pad", "volume", 0.16, 0.16, 0, 1 / 64),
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
    # out, a slow wobble in the filter, a plate. They sit under the arpeggio.
    pad = kiln.Synth(polyphony=4)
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


class Track:
    """The song: its instruments, a Sequencer holding every part, and a conductor.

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
        self.ceiling = kiln.master.limiter.ceiling  # given back by close()
        kiln.master.limiter.ceiling = CEILING_DB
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
            first += bars
        for part in ("kick", "hat", "open_hat", "clap", "ride"):
            lines[part] = "".join(lines[part]) if part in self.parts else ""
            self.seq.pattern(self.instruments[part], lines[part])
        for part in ("bass", "arp", "riser"):
            if part not in self.parts:
                lines[part] = [None] * (self.bars * STEPS_PER_BAR)
            self.seq.notes(self.instruments[part], lines[part])
        self.lines = lines  # what each part plays on every step, for the visuals
        self.cues = self._cues()
        self.next_cue = 0
        self.last_beat = 0.0
        self.chord = None  # the pad chord sounding, as its name

    def _cues(self) -> list:
        """What the conductor does, and when: (beat, kind, args), in order.

        A ramp is handed to the sequencer an 8th note before its bar (bar 0's before
        ``start``), and starts on the next bar line; a pad chord is played on its bar.
        """
        cues = []
        for name, first, bars in self.sections:
            for part, control, start, end, at, length in AUTOMATION.get(name, []):
                if part in self.parts:
                    beat = max(4 * (first + at) - 0.5, 0.0)  # bar 0's go before start()
                    cues.append((beat, "ramp", (part, control, start, end, length)))
            for bar in range(bars):
                if "pad" not in self.parts:
                    break
                if pad_plays(name, bar) and bar % 2 == 0:
                    chord = CHORDS[bar // 2 % len(CHORDS)]
                    cues.append((4.0 * (first + bar), "chord", chord))
                elif not pad_plays(name, bar) and (bar > 0 or first > 0):
                    previous = self._section_at(first + bar - 1)
                    if pad_plays(previous[0], first + bar - 1 - previous[1]):
                        cues.append((4.0 * (first + bar), "release", None))
        return sorted(cues, key=lambda cue: cue[0])

    def _section_at(self, bar: int):
        for name, first, bars in self.sections:
            if first <= bar < first + bars:
                return name, first, bars
        return self.sections[-1]

    def start(self) -> None:
        """Starts the track from the top: the cues due at bar 0 go first."""
        self.next_cue = 0
        self.last_beat = 0.0
        self.chord = None
        while self.next_cue < len(self.cues) and self.cues[self.next_cue][0] == 0.0:
            self._do(self.cues[self.next_cue])  # before start(): it begins on bar 0
            self.next_cue += 1
        self.seq.start()

    def stop(self) -> None:
        self.seq.stop()
        self.instruments["pad"].note_off()
        self.instruments["riser"].note_off()

    def close(self) -> None:
        """Stops the track and gives the master limiter its ceiling back."""
        self.stop()
        kiln.master.limiter.ceiling = self.ceiling

    @property
    def beat(self) -> float:
        """Where the track is, as heard, in beats from its start (wrapping when it loops)."""
        return self.seq.beat % self.beats if self.loop else self.seq.beat

    def section(self) -> tuple[str, int]:
        """The section being heard and the bar within it."""
        bar = min(int(self.beat // 4), self.bars - 1)
        name, first, _ = self._section_at(bar)
        return name, bar - first

    def conduct(self) -> None:
        """Plays the cues that are due. Call it once per frame (or per rendered chunk)."""
        beat = self.beat
        if beat < self.last_beat:  # looped back to the top
            self.next_cue = 0
        self.last_beat = beat
        while self.next_cue < len(self.cues) and self.cues[self.next_cue][0] <= beat:
            self._do(self.cues[self.next_cue])
            self.next_cue += 1

    def _do(self, cue) -> None:
        _, kind, args = cue
        pad = self.instruments["pad"]
        if kind == "ramp":
            part, control, start, end, bars = args
            self.seq.ramp(self.instruments[part], control, start, end, bars=bars)
        elif kind == "chord":
            name, _, _, voicing = args
            pad.note_off()
            for note in voicing:
                pad.note_on(440.0 * 2.0 ** ((note - 69) / 12), 0.8)
            self.chord = name
        else:
            pad.note_off()
            self.chord = None


def render_track(arrangement=ARRANGEMENT, parts=PARTS, tail: float = TAIL_S) -> np.ndarray:
    """Renders the track offline, once through, frame by frame as a sketch would play it.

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
    frame = SR // 60
    out, done = [], 0
    track.start()
    while done < total:
        n = min(frame, (stop_at if done < stop_at else total) - done)
        out.append(render(n / SR))
        done += n
        if done == stop_at:
            track.stop()
        track.conduct()
    track.close()
    audio = np.concatenate(out)
    del track
    return audio


def mastered(audio: np.ndarray, peak_db: float = -1.0) -> np.ndarray:
    """The track made loud for a file: raised so its loudest sample is at ``peak_db`` dBFS.

    Live, the limiter holds the mix at ``CEILING_DB`` (-14.5 dBFS), where the kicks pump
    it; a file gets the rest of the way to full scale as one fixed gain.
    """
    return audio * (10.0 ** (peak_db / 20.0) / float(np.abs(audio).max()))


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
        kiln.set_frame_rate(60)
        kiln.set_background_auto(False)
        kiln.set_circle_resolution(64)
        self.track = Track()
        self.bands = np.zeros(N_BANDS)
        # Lows red, through amber and green, to violet highs: one colour per band.
        self.colors = np.array(
            [kiln.Color.from_hsb(8 + 180 * i / (N_BANDS - 1), 200, 255) for i in range(N_BANDS)]
        )[:, :3].astype(float)
        self.track.start()

    def update(self):
        self.track.conduct()
        self.bands = kiln.get_spectrum(N_BANDS)

    def key_pressed(self, key):
        if key == ord(" "):
            if self.track.seq.playing:
                self.track.stop()
            else:
                self.track.start()

    def draw(self):
        width, height = kiln.get_window_size()
        if kiln.get_frame_num() == 0:
            kiln.background(*BACKGROUND)
        kiln.enable_alpha_blending()
        kiln.set_color(*BACKGROUND, 70)  # a translucent wipe: what moves leaves a trail
        kiln.draw_rectangle(0, 0, width, height)

        track = self.track
        beat = track.beat
        step = int(beat * 4) % len(track.lines["arp"])
        section, bar = track.section()
        kick = track.lines["kick"]
        on_kick = bool(kick) and kick[(step // 4) * 4] != "."
        pulse = (1.0 - beat % 1.0) ** 3 if on_kick and track.seq.playing else 0.0
        cx, cy = width / 2, height * 0.46
        size = min(width, height)
        self.draw_rays(cx, cy, size * 0.17, size * 0.2, pulse)
        self.draw_arp(cx, cy, size * 0.33, step)
        self.draw_core(cx, cy, size * 0.12, pulse, section)
        self.draw_timeline(width, height)
        name = track.chord or "-"
        kiln.draw_bitmap_string_highlight(
            f"melodic techno   122 BPM   A minor\n"
            f"{section:9s}  bar {int(beat // 4) + 1:2d}/{track.bars}  beat {int(beat) % 4 + 1}"
            f"   pad {name:2s}   arp filter {track.instruments['arp'].cutoff:4.0f} Hz",
            16,
            24,
            kiln.Color(*BACKGROUND),
            kiln.Color(230, 230, 240),
        )

    def draw_core(self, cx, cy, radius, pulse, section):
        """The kick: a glowing core that thumps on every kick and fades through the beat."""
        r, g, b = SECTION_COLORS[section]
        kiln.enable_blend_mode(kiln.BlendMode.ADD)
        # A soft glow: many faint discs added up, brightest in the middle.
        reach = radius * (0.75 + 0.5 * pulse)
        for i in range(14):
            t = 1.0 - i / 14
            kiln.set_color(r, g, b, int((6 + 16 * pulse) * (1.2 - t)))
            kiln.draw_circle(cx, cy, reach * t)
        kiln.set_color(255, 225, 190, int(90 + 165 * pulse))
        kiln.draw_circle(cx, cy, radius * 0.18 * (1.0 + 0.8 * pulse))
        kiln.enable_alpha_blending()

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
        kiln.set_line_width(3)
        kiln.enable_blend_mode(kiln.BlendMode.ADD)
        for start, end, colors in segments:
            kiln.draw_lines(start, end, colors)
        kiln.enable_alpha_blending()

    def draw_arp(self, cx, cy, radius, step):
        """The bar's 16 arpeggio steps round a ring; pitch is height, the heard step lit."""
        notes = self.track.lines["arp"]
        bar_start = step - step % STEPS_PER_BAR
        opening = kiln.map(self.track.instruments["arp"].cutoff, 250, 4200, 0.0, 1.0, clamp=True)
        points = []
        for i in range(STEPS_PER_BAR):
            note = notes[bar_start + i]
            angle = 2 * math.pi * i / STEPS_PER_BAR - math.pi / 2
            if note is None:
                points.append(None)
                continue
            r = radius * (0.85 + 0.012 * (note - 57))
            points.append((cx + r * math.cos(angle), cy + r * math.sin(angle), i))
        # Faint guide ring, then the line through the bar's notes, then the notes.
        kiln.no_fill()
        kiln.set_line_width(1)
        kiln.set_color(255, 255, 255, 18)
        kiln.draw_circle(cx, cy, radius * 0.85)
        kiln.fill()
        heard = step % STEPS_PER_BAR
        kiln.enable_blend_mode(kiln.BlendMode.ADD)
        kiln.set_line_width(2)
        played = [p for p in points if p is not None and p[2] <= heard]
        for a, b in zip(played, played[1:], strict=False):
            kiln.set_color(120, 200, 255, int(40 + 120 * opening))
            kiln.draw_line(a[0], a[1], b[0], b[1])
        for p in points:
            if p is None:
                continue
            x, y, i = p
            if i == heard:
                kiln.set_color(255, 240, 220, 255)
                kiln.draw_circle(x, y, 9 + 6 * opening)
                kiln.set_color(120, 200, 255, int(80 + 100 * opening))
                kiln.draw_circle(x, y, 22 + 18 * opening)
            elif i < heard:
                kiln.set_color(120, 200, 255, int(90 + 140 * opening))
                kiln.draw_circle(x, y, 5)
            else:
                kiln.set_color(255, 255, 255, 40)
                kiln.draw_circle(x, y, 3)
        kiln.enable_alpha_blending()

    def draw_timeline(self, width, height):
        """The arrangement, a block per section, with the playhead."""
        track = self.track
        x0, y, w, h = 40, height - 46, width - 80, 14
        for name, first, bars in track.sections:
            x = x0 + w * first / track.bars
            kiln.set_color(*SECTION_COLORS[name], 110)
            kiln.draw_rectangle(x + 1, y, w * bars / track.bars - 2, h)
            kiln.set_color(230, 230, 240)
            kiln.draw_bitmap_string(name, x + 4, y + h + 14)
        head = x0 + w * track.beat / track.beats
        kiln.set_color(255, 255, 255)
        kiln.draw_rectangle(head - 1, y - 6, 3, h + 12)


if __name__ == "__main__":
    if "--render" in sys.argv:
        path = sys.argv[sys.argv.index("--render") + 1]
        audio = mastered(render_track())
        save_audio(path, audio)
        print(f"{path}: {len(audio) / SR:.1f} s")
    else:
        from _common import run_example

        if "--frames" in sys.argv:
            kiln.set_sound_volume(0.0)  # a scripted run: play silently
        run_example(MelodicTechno(), 1280, 800, "melodic techno")
