"""A little arcade toy: bouncing balls pluck a melody, and everything they touch goes bling.

Each glowing ball bounces on a string stretched across the floor and plucks it
with a synth pluck (``kiln.Pluck``) at its own note of A minor pentatonic. The balls
fall from heights picked so their bounces keep time, two to six eighth notes at 110 BPM, so together
they play a looping, shifting melody, like a music box. The string shakes where it
was plucked, in the ball's colour.

Gold coins float above. A ball that flies through one collects it, with an sfxr
"coin" (``kiln.Sfx``); every tenth coin is a "powerup". Each sound is a preset with a
fixed seed, so each event always sounds the same; press ``r`` for a new random sound,
its seed printed on the screen.

Controls:

- click empty space: a new ball ("jump"); click a ball: pop it ("explosion");
- space: fire a laser from the cannon at the mouse ("laser"); it collects the coins it
  crosses and pops the balls it hits ("hit");
- r: a random sound, with a new seed.

Under ``--frames N`` the sketch plays silently. Needs the sound extra:
pip install "kiln-gl[sound]".

Run: uv run python examples/13_sfx.py [--frames N]
"""

import math
import sys

from _common import run_example

import kiln

WIDTH, HEIGHT = 1024, 768
FLOOR = 660  # the string
GRAVITY = 1400.0  # px per second squared
BPM = 110.0
EIGHTH = 30.0 / BPM
# A minor pentatonic, low to high; each ball plucks one note.
NOTES = ("A2", "C3", "D3", "E3", "G3", "A3", "C4", "D4", "E4", "G4")
# Each starting ball: (note, bounce period in eighth notes).
BALLS = (("A2", 6), ("E3", 4), ("A3", 3), ("C4", 5), ("E4", 2))
MAX_BALLS = 9
N_COINS = 5
COIN_R = 15
POWERUP_EVERY = 10
# Each event's sound: an sfxr preset and a seed, at a volume.
SOUNDS = {
    "coin": ("coin", 3, 0.35),
    "jump": ("jump", 5, 0.35),
    "explosion": ("explosion", 3, 0.25),
    "laser": ("laser", 4, 0.3),
    "hit": ("hit", 2, 0.3),
    "powerup": ("powerup", 1, 0.35),
    "random": ("random", 0, 0.2),  # random sounds vary most in level
}
BACKGROUND = (12, 10, 24)


def note_hue(note: str) -> float:
    """A hue (0..255) per note: low notes red, high notes violet."""
    return 10 + 200 * NOTES.index(note) / (len(NOTES) - 1)


class Ball:
    def __init__(self, x: float, note: str, eighths: float, vx: float, y: float | None = None):
        self.note = note
        self.freq = kiln.sound.note_to_freq(note)
        self.radius = 26 - 1.6 * NOTES.index(note)  # low notes are big balls
        self.period = eighths * EIGHTH  # seconds between bounces
        self.v0 = GRAVITY * self.period / 2  # the launch speed that keeps that time
        self.x = x
        self.y = FLOOR - self.radius if y is None else y
        self.vx = vx
        self.vy = -self.v0 if y is None else 0.0
        self.glow = 0.0
        self.trail: list[tuple[float, float]] = []

    @property
    def hue(self) -> float:
        return note_hue(self.note)


class SfxExample(kiln.App):
    def setup(self):
        kiln.set_frame_rate(60)
        self.lead = kiln.Pluck()
        self.lead.decay = 0.7
        self.lead.brightness = 0.6
        self.lead.volume = 0.8
        self.sounds = {}
        for name, (_, _, volume) in SOUNDS.items():
            sfx = kiln.Sfx()
            sfx.volume = volume
            self.sounds[name] = sfx
        self.seed = SOUNDS["random"][1]
        self.time = 0.0
        self.balls = []
        for i, (note, eighths) in enumerate(BALLS):
            x = WIDTH * (i + 1) / (len(BALLS) + 1)
            self.balls.append(Ball(x, note, eighths, vx=(-1) ** i * (40 + 15 * i)))
        self.coins = [self.new_coin() for _ in range(N_COINS)]
        self.score = 0
        self.plucks = 0  # notes played (the tests read it)
        self.waves = []  # the string's ripples: [x, age, hue, strength]
        self.sparks = []  # [x, y, vx, vy, life, hue]
        self.beam = None  # [x1, y1, x2, y2, age]
        self.flash = 0.0
        self.message = ""

    def new_coin(self) -> list:
        return [kiln.random(80, WIDTH - 80), kiln.random(170, FLOOR - 230), kiln.random(0, 6.3)]

    def play(self, name: str) -> None:
        preset, seed, _ = SOUNDS[name]
        self.sounds[name].play(preset, seed=seed)  # the same sound every time

    # --- the world --------------------------------------------------------------

    def update(self):
        dt = min(max(kiln.get_last_frame_time(), 1 / 120), 0.05)
        self.time += dt
        for ball in self.balls:
            ball.vy += GRAVITY * dt
            ball.x += ball.vx * dt
            ball.y += ball.vy * dt
            if ball.x < ball.radius or ball.x > WIDTH - ball.radius:
                ball.vx = -ball.vx
                ball.x = min(max(ball.x, ball.radius), WIDTH - ball.radius)
            if ball.y > FLOOR - ball.radius and ball.vy > 0:
                ball.y = FLOOR - ball.radius
                # Back up at its own speed (a kicked ball eases back to it): it keeps time.
                ball.vy = -(ball.v0 + 0.6 * max(ball.vy - ball.v0, 0.0))
                self.pluck(ball)
            ball.glow *= math.exp(-dt / 0.25)
            ball.trail = ([(ball.x, ball.y)] + ball.trail)[:10]
            self.collect_coins(ball)
        for coin in self.coins:
            coin[2] += dt * 3.0
        for wave in self.waves:
            wave[1] += dt
        self.waves = [w for w in self.waves if w[1] < 1.6]
        for spark in self.sparks:
            spark[0] += spark[2] * dt
            spark[1] += spark[3] * dt
            spark[3] += 300 * dt
            spark[4] -= dt * 1.5
        self.sparks = [s for s in self.sparks if s[4] > 0]
        if self.beam is not None:
            self.beam[4] += dt
            if self.beam[4] > 0.25:
                self.beam = None
        self.flash *= math.exp(-dt / 0.3)

    def pluck(self, ball: Ball) -> None:
        self.lead.note_on(ball.freq, 0.75 + 0.25 * min(ball.vy / -ball.v0, 1.0) ** 2)
        self.plucks += 1
        ball.glow = 1.0
        self.waves.append([ball.x, 0.0, ball.hue, ball.radius / 26])

    def collect_coins(self, ball: Ball) -> None:
        for coin in self.coins:
            if math.hypot(ball.x - coin[0], ball.y - coin[1]) < ball.radius + COIN_R:
                self.take_coin(coin)

    def take_coin(self, coin: list) -> None:
        self.burst(coin[0], coin[1], 18, 38)
        coin[:] = self.new_coin()
        self.score += 1
        if self.score % POWERUP_EVERY == 0:
            self.play("powerup")
            self.flash = 1.0
            self.message = f"{self.score} coins!"
            for ball in self.balls:
                ball.glow = 1.0
        else:
            self.play("coin")

    def burst(self, x: float, y: float, count: int, hue: float, speed: float = 240) -> None:
        for _ in range(count):
            angle = kiln.random(0, 2 * math.pi)
            v = kiln.random(0.3, 1.0) * speed
            life = kiln.random(0.6, 1.0)
            self.sparks.append([x, y, math.cos(angle) * v, math.sin(angle) * v - 80, life, hue])

    def pop(self, ball: Ball, sound: str) -> None:
        self.balls.remove(ball)
        self.burst(ball.x, ball.y, 40, ball.hue, 320)
        self.play(sound)

    # --- input ------------------------------------------------------------------

    def mouse_pressed(self, x, y, button):
        for ball in self.balls:
            if math.hypot(x - ball.x, y - ball.y) < ball.radius + 6:
                self.pop(ball, "explosion")
                return
        if len(self.balls) >= MAX_BALLS:
            self.message = f"{MAX_BALLS} balls at most: pop one"
            return
        note = NOTES[int(kiln.random(0, len(NOTES)))]
        eighths = int(kiln.random(2, 7))
        y = min(y, FLOOR - 40)
        self.balls.append(Ball(x, note, eighths, vx=kiln.random(-90, 90), y=y))
        self.play("jump")

    def key_pressed(self, key):
        if key == ord(" "):
            self.fire()
        elif key == ord("r"):
            self.seed += 1
            self.sounds["random"].play("random", seed=self.seed)
            self.message = f"random sound, seed {self.seed}"

    def fire(self) -> None:
        """A laser from the cannon towards the mouse, to the edge of the screen."""
        x0, y0 = WIDTH / 2, FLOOR - 18
        dx, dy = self.mouse_x - x0, min(self.mouse_y - y0, -1.0)
        length = math.hypot(dx, dy)
        dx, dy = dx / length, dy / length
        reach = 2000.0
        self.beam = [x0, y0, x0 + dx * reach, y0 + dy * reach, 0.0]
        self.play("laser")

        def distance(px, py):  # from the beam (a ray) to a point
            t = max((px - x0) * dx + (py - y0) * dy, 0.0)
            return math.hypot(px - x0 - t * dx, py - y0 - t * dy)

        for coin in list(self.coins):
            if distance(coin[0], coin[1]) < COIN_R + 4:
                self.take_coin(coin)
        for ball in list(self.balls):
            if distance(ball.x, ball.y) < ball.radius:
                self.pop(ball, "hit")

    # --- drawing ----------------------------------------------------------------

    def draw(self):
        kiln.background(*(int(c + 40 * self.flash) for c in BACKGROUND))
        self.draw_stars()
        kiln.enable_blend_mode(kiln.BlendMode.ADD)
        self.draw_string()
        self.draw_coins()
        self.draw_balls()
        for x, y, _, _, life, hue in self.sparks:
            kiln.set_color(kiln.Color.from_hsb(hue, 150, 255, int(220 * life)))
            kiln.draw_circle(x, y, 1.2 + 2.5 * life)
        self.draw_beam()
        kiln.enable_blend_mode(kiln.BlendMode.ALPHA)
        self.draw_cannon()
        kiln.set_color(255, 220, 120)
        kiln.draw_bitmap_string(f"coins {self.score}", 24, 32)
        kiln.set_color(255, 255, 255, 150)
        kiln.draw_bitmap_string(self.message, 24, 52)
        kiln.set_color(255, 255, 255, 90)
        kiln.draw_bitmap_string(
            "click: new ball / pop a ball    space: laser at the mouse    r: random sound",
            24,
            HEIGHT - 24,
        )

    def draw_stars(self) -> None:
        for i in range(60):
            x = (i * 157.3) % WIDTH
            y = (i * 97.1) % (FLOOR - 60)
            twinkle = 0.5 + 0.5 * math.sin(self.time * (0.7 + i % 5 * 0.3) + i)
            kiln.set_color(200, 210, 255, int(30 + 60 * twinkle))
            kiln.draw_circle(x, y, 1.0 + (i % 3) * 0.4)

    def draw_string(self) -> None:
        """The floor string, shaken where each ball plucked it: a decaying standing wave."""
        kiln.set_line_width(2)
        kiln.no_fill()
        for layer, alpha in ((6, 40), (2, 200)):
            kiln.set_line_width(layer)
            kiln.set_color(170, 160, 255, alpha)
            kiln.begin_shape()
            for i in range(0, WIDTH + 1, 8):
                y = FLOOR
                for x0, age, _, strength in self.waves:
                    reach = 1.0 - min(abs(i - x0) / 260.0, 1.0)  # a bump around the pluck
                    y += 20 * strength * reach * math.exp(-age / 0.35) * math.sin(age * 55)
                kiln.vertex(i, y)
            kiln.end_shape()
        for x0, age, hue, _ in self.waves:  # a glow at each pluck, in its ball's colour
            kiln.fill()
            kiln.set_color(kiln.Color.from_hsb(hue, 200, 255, int(120 * math.exp(-age / 0.3))))
            kiln.draw_ellipse(x0, FLOOR, 90 + 160 * age, 10)
        kiln.fill()

    def draw_coins(self) -> None:
        for x, y, phase in self.coins:
            spin = abs(math.cos(phase))  # a coin turning: its width breathes
            kiln.set_color(255, 190, 60, 50)
            kiln.draw_circle(x, y, COIN_R + 8)
            kiln.set_color(255, 200, 70)
            kiln.draw_ellipse(x, y, 2 * COIN_R * (0.2 + 0.8 * spin), 2 * COIN_R)
            kiln.set_color(255, 240, 170)
            kiln.draw_ellipse(x, y, 2 * COIN_R * 0.45 * (0.2 + 0.8 * spin), COIN_R)

    def draw_balls(self) -> None:
        for ball in self.balls:
            for k, (tx, ty) in enumerate(ball.trail[1:]):  # a fading trail
                kiln.set_color(kiln.Color.from_hsb(ball.hue, 200, 255, 26 - 2 * k))
                kiln.draw_circle(tx, ty, ball.radius * (1 - k / 14))
            kiln.set_color(kiln.Color.from_hsb(ball.hue, 200, 255, int(40 + 90 * ball.glow)))
            kiln.draw_circle(ball.x, ball.y, ball.radius * (1.6 + 0.8 * ball.glow))
            kiln.set_color(kiln.Color.from_hsb(ball.hue, 170, 255))
            kiln.draw_circle(ball.x, ball.y, ball.radius)
            kiln.set_color(255, 255, 255, 160)
            r = ball.radius
            kiln.draw_circle(ball.x - 0.3 * r, ball.y - 0.3 * r, 0.3 * r)

    def draw_beam(self) -> None:
        if self.beam is None:
            return
        x1, y1, x2, y2, age = self.beam
        fade = 1.0 - age / 0.25
        for width, alpha in ((14, 50), (6, 120), (2, 255)):
            kiln.set_line_width(width)
            kiln.set_color(255, 80, 120, int(alpha * fade))
            kiln.draw_line(x1, y1, x2, y2)

    def draw_cannon(self) -> None:
        x0, y0 = WIDTH / 2, FLOOR - 18
        angle = math.atan2(min(self.mouse_y - y0, -1.0), self.mouse_x - x0)
        kiln.set_line_width(8)
        kiln.set_color(120, 110, 170)
        kiln.draw_line(x0, y0, x0 + 30 * math.cos(angle), y0 + 30 * math.sin(angle))
        kiln.set_color(150, 140, 200)
        kiln.draw_circle(x0, y0 + 4, 16)


if __name__ == "__main__":
    if "--frames" in sys.argv:
        kiln.set_sound_volume(0.0)  # a scripted run plays silently
    run_example(SfxExample(), WIDTH, HEIGHT, "sfx example")
