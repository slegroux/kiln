"""kiln.film: the picture, the sound under it, a film that starts part way, and its refusals."""

import os
import wave

import numpy as np
import pytest

import kiln

av = pytest.importorskip("av")
pytest.importorskip("numba")

SIZE = (64, 48)
FPS = 20
FLASH = 10  # the frame at which the sketch turns red and plays a note, 0.5 s in


class Flash(kiln.App):
    """Black and silent, then red with a note, from frame FLASH on."""

    def setup(self):
        self.drawn = []
        self.synth = kiln.Synth()

    def update(self):
        if kiln.clock.frame == FLASH:
            self.synth.note_on(440)

    def draw(self):
        self.drawn.append(kiln.clock.frame)
        kiln.background(200 if kiln.clock.frame >= FLASH else 0, 0, 0)


class Silent(kiln.App):
    def draw(self):
        kiln.background(40, 80, 120)


def read(path):
    """The film's middle pixel, frame by frame, and its sound, (samples, 2)."""
    with av.open(str(path)) as film:
        pixels = [f.to_ndarray(format="rgb24")[24, 32] for f in film.decode(video=0)]
    with av.open(str(path)) as film:
        sound = np.concatenate([f.to_ndarray().T for f in film.decode(audio=0)])
    return np.array(pixels, int), sound


def first_sound(sound, rate=48000):
    return np.argmax(np.abs(sound).max(axis=1) > 0.01) / rate


def write_beep(path, at, seconds=1.0, rate=44100, channels=1):
    """A WAV, silent but for a tone from ``at`` seconds on."""
    t = np.arange(round(seconds * rate)) / rate
    tone = np.where(t >= at, 0.5 * np.sin(2 * np.pi * 440 * t), 0.0)
    with wave.open(str(path), "wb") as out:
        out.setnchannels(channels)
        out.setsampwidth(2)
        out.setframerate(rate)
        out.writeframes(np.repeat(tone * 32767, channels).astype("<i2").tobytes())
    return path


@pytest.mark.gpu
def test_a_film_has_every_frame_and_the_sketchs_own_sound(tmp_path):
    kiln.film(Flash(), tmp_path / "a.mp4", 1.0, SIZE, fps=FPS)
    pixels, sound = read(tmp_path / "a.mp4")
    assert len(pixels) == FPS
    assert np.abs(pixels[FLASH - 1] - [0, 0, 0]).max() <= 3
    assert np.abs(pixels[FLASH] - [200, 0, 0]).max() <= 3
    assert len(sound) == pytest.approx(48000, abs=1024)
    assert first_sound(sound) == pytest.approx(0.5, abs=0.02)
    assert [p.name for p in tmp_path.iterdir()] == ["a.mp4"]


@pytest.mark.gpu
def test_a_film_that_starts_part_way_is_that_part_of_the_whole(tmp_path):
    app = Flash()
    kiln.film(app, tmp_path / "a.mp4", 0.5, SIZE, fps=FPS, start=1.5)
    pixels, sound = read(tmp_path / "a.mp4")
    assert app.drawn == list(range(10, 40))  # a second before the start, and no earlier
    assert len(pixels) == 10
    assert np.abs(pixels[0] - [200, 0, 0]).max() <= 3
    assert first_sound(sound) < 0.01  # the note started before the film is sounding


@pytest.mark.gpu
@pytest.mark.parametrize(
    ("sound_at", "start", "heard"),
    [(0.0, 0.0, 0.4), (0.3, 0.0, 0.7), (-0.2, 0.0, 0.2), (0.3, 0.5, 0.2)],
)
def test_a_sound_file_is_laid_under_the_picture_in_the_sketchs_time(
    tmp_path, sound_at, start, heard
):
    beep = write_beep(tmp_path / "beep.wav", at=0.4)
    out = tmp_path / "a.mp4"
    kiln.film(Silent(), out, 1.0, SIZE, fps=FPS, sound=beep, sound_at=sound_at, start=start)
    assert first_sound(read(out)[1]) == pytest.approx(heard, abs=0.02)


@pytest.mark.gpu
@pytest.mark.parametrize("channels", [1, 2])
def test_a_sound_file_keeps_its_loudness(tmp_path, channels):
    beep = write_beep(tmp_path / "beep.wav", at=0.0, channels=channels)
    kiln.film(Silent(), tmp_path / "a.mp4", 1.0, SIZE, fps=FPS, sound=beep)
    sound = read(tmp_path / "a.mp4")[1][4800:43200]
    assert np.sqrt(np.mean(sound**2, axis=0)) == pytest.approx([0.5 / np.sqrt(2)] * 2, rel=0.03)


@pytest.mark.gpu
def test_a_film_fades_out_to_black_and_silence(tmp_path):
    kiln.film(Flash(), tmp_path / "a.mp4", 2.0, SIZE, fps=FPS)
    kiln.film(Flash(), tmp_path / "b.mp4", 2.0, SIZE, fps=FPS, fade=1.0)
    (whole, loud), (faded, quiet) = read(tmp_path / "a.mp4"), read(tmp_path / "b.mp4")
    assert np.abs(whole[:20] - faded[:20]).max() <= 3  # nothing changes before the fade
    assert faded[29][0] == pytest.approx(100, abs=4)  # half way through it
    assert faded[-1].max() <= 3 and whole[-1][0] > 190

    def loudness(sound, at):
        return np.sqrt(np.mean(sound[round(at * 48000) :][:4800] ** 2))

    assert loudness(quiet, 0.8) == pytest.approx(loudness(loud, 0.8), rel=0.05)
    assert loudness(quiet, 1.45) == pytest.approx(loudness(loud, 1.45) / 2, rel=0.1)
    assert loudness(quiet, 1.9) < loudness(loud, 1.9) / 10


@pytest.mark.gpu
def test_a_sketch_that_fails_leaves_the_old_film_and_the_audio_setting(tmp_path, monkeypatch):
    monkeypatch.setenv("KILN_AUDIO", "Offline")

    class Broken(Silent):
        def update(self):
            if kiln.clock.frame == 3:
                raise ZeroDivisionError

    (tmp_path / "a.mp4").write_bytes(b"old")
    with pytest.raises(ZeroDivisionError):
        kiln.film(Broken(), tmp_path / "a.mp4", 1.0, SIZE, fps=FPS)
    assert [p.name for p in tmp_path.iterdir()] == ["a.mp4"]
    assert (tmp_path / "a.mp4").read_bytes() == b"old"
    assert os.environ["KILN_AUDIO"] == "Offline"


@pytest.mark.gpu
def test_a_sketch_that_exits_ends_the_film(tmp_path):
    class Short(Silent):
        def update(self):
            if kiln.clock.frame == 4:
                kiln.exit()

    kiln.film(Short(), tmp_path / "a.mp4", 1.0, SIZE, fps=FPS)
    assert len(read(tmp_path / "a.mp4")[0]) == 5
    with pytest.raises(RuntimeError, match="ended before the film's start"):
        kiln.film(Short(), tmp_path / "b.mp4", 1.0, SIZE, fps=FPS, start=2.0)


@pytest.mark.parametrize(
    ("change", "error", "message"),
    [
        ({"path": "a.mov"}, ValueError, "writes an .mp4"),
        ({"path": "nowhere/a.mp4"}, FileNotFoundError, "no folder"),
        ({"seconds": 0}, ValueError, "seconds"),
        ({"start": -1}, ValueError, "start"),
        ({"fade": -1}, ValueError, "fade"),
        ({"sound_at": float("nan")}, ValueError, "sound_at"),
        ({"fps": 0}, ValueError, "fps"),
        ({"size": (63, 48)}, ValueError, "even width and height"),
        ({"sound": "nothing.wav"}, FileNotFoundError, "no sound file"),
    ],
)
def test_a_film_that_cannot_be_made_says_why(tmp_path, monkeypatch, change, error, message):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(error, match=message):
        kiln.film(Silent(), **{"path": "a.mp4", "seconds": 1.0, "size": SIZE} | change)
