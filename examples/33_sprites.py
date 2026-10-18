"""Sprites: three hundred dragons flock, each wearing the same drawing.

The drawing is the cobalt dragon on a Ming porcelain jar (early 15th century), from The
Metropolitan Museum of Art, in the public domain (see NOTICE; the same photograph as
05_image_loader.py). The example crops the dragon out of the photograph with numpy and fades
its edge to transparent in an oval.

Each dragon is an agent that follows the three rules of Craig Reynolds' boids (1987), and
one call, ``kiln.images``, draws all three hundred: each at its agent's position, turned
to its heading, sized by its own scale and tinted gold the more crowded it is. The drawing
faces left, so a dragon flying right is mirrored (a negative width) and one flying left is
turned a half turn: either way it flies right side up.

Keys    space pause   h caption   esc quit
Mouse   move it near the dragons to scatter them

Run: uv run python examples/33_sprites.py [--frames N]
"""

import math
from pathlib import Path

import numpy as np
from _common import run_example
from _kiln_touch import CLAY, caption

import kiln
from kiln import agents

W, H = 1280, 800
N = 300
JAR = Path(__file__).resolve().parent.parent / "docs/assets/images/ming-jar-dragon.jpg"
DRAGON = (slice(195, 385), slice(85, 300))  # the dragon's rows and columns in the photograph
SIGHT = 70.0  # how far a dragon sees its neighbours, in points
SPACE = 34.0  # the personal space it keeps
SEPARATE, ALIGN, COHERE, WANDER = 3.0, 1.4, 0.3, 90.0
FEAR = 160.0  # how close the mouse must come before a dragon flees
CRUISE = 110.0  # points per second
MAX_SPEED = 190.0
CROWD = 10  # neighbours at which a dragon is its brightest


def cut_out_dragon() -> np.ndarray:
    """Returns the dragon as RGBA: the painted jar in an oval that fades to transparent."""
    photo = np.asarray(kiln.Image(JAR).pixels)[DRAGON]
    y, x = np.mgrid[0 : photo.shape[0], 0 : photo.shape[1]]
    oval = np.hypot((x / photo.shape[1] - 0.5) / 0.5, (y / photo.shape[0] - 0.5) / 0.5)
    rgba = np.empty((*photo.shape[:2], 4), np.uint8)
    rgba[..., :3] = photo[..., :3]
    rgba[..., 3] = np.clip((1.0 - oval) / 0.25, 0, 1) * 255
    return rgba


class Dragon(agents.Agent):
    crowd: float = 0.0  # how crowded the dragon is, 0 to 1, eased

    def step(self, dt, mx, my):
        count = 0
        for _other in self.neighbours:
            count += 1
        self.crowd += (min(count / CROWD, 1.0) - self.crowd) * min(1.0, 3.0 * dt)
        ax, ay = agents.align(self, SIGHT)
        cx, cy = agents.cohere(self, SIGHT)
        sx, sy = agents.separate(self, SPACE)
        wx, wy = agents.wander(self, WANDER)
        speed = max(math.hypot(self.vel[0], self.vel[1]), 1e-9)
        ease = (CRUISE / speed - 1.0) * 0.8  # back toward cruising speed
        fx, fy = 0.0, 0.0
        if math.hypot(self.pos[0] - mx, self.pos[1] - my) < FEAR:  # nan while the mouse is away
            fx, fy = agents.flee(self, (mx, my), MAX_SPEED)
        self.vel[0] += (ALIGN * ax + COHERE * cx + SEPARATE * sx + wx + ease * self.vel[0]) * dt
        self.vel[1] += (ALIGN * ay + COHERE * cy + SEPARATE * sy + wy + ease * self.vel[1]) * dt
        self.vel[0] += 4 * fx * dt
        self.vel[1] += 4 * fy * dt
        speed = math.hypot(self.vel[0], self.vel[1])
        if speed > MAX_SPEED:
            self.vel[0] *= MAX_SPEED / speed
            self.vel[1] *= MAX_SPEED / speed
        self.pos[0] = (self.pos[0] + self.vel[0] * dt) % W  # the world wraps around
        self.pos[1] = (self.pos[1] + self.vel[1] * dt) % H


class Sprites(kiln.App):
    def setup(self):
        kiln.window.title = "Sprites"
        kiln.clock.target_fps = 60
        kiln.window.background = CLAY
        self.drawing = kiln.Image.from_pixels(cut_out_dragon())
        rng = self.rng = np.random.default_rng(1987)
        heading = rng.uniform(0, 2 * np.pi, N)
        self.pop = Dragon.population(
            N,
            pos=rng.uniform((0, 0), (W, H), (N, 2)),
            vel=np.column_stack([np.cos(heading), np.sin(heading)]) * CRUISE,
        )
        self.scale = rng.uniform(38, 70, N)  # each dragon's own width
        self.mouse = (math.nan, math.nan)
        self.paused = False
        self.caption = True

    def update(self):
        for dt in kiln.clock.fixed_steps(60):
            if not self.paused:
                self.pop.sense(SIGHT)
                Dragon.run(self.pop, dt, *self.mouse, rng=self.rng)

    def draw(self):
        pop = self.pop
        heading = np.arctan2(pop.vel[:, 1], pop.vel[:, 0])
        gild = np.array([0, 90, 190])  # a crowded dragon is gilded, a lone one white
        tint = 255 - pop.crowd[:, None] * gild
        left = np.cos(heading) < 0
        angle = np.where(left, heading + np.pi, heading)
        kiln.images(self.drawing, pop.pos, np.where(left, self.scale, -self.scale), angle, tint)
        if self.caption:
            caption(
                "Sprites",
                f"{N} agents, one kiln.images call: each drawn at its own place, size, angle, tint",
                "dragon from a Ming jar, The Metropolitan Museum of Art, public domain",
            )

    def mouse_moved(self, x, y):
        self.mouse = (x, y)

    def mouse_exited(self, x, y):
        self.mouse = (math.nan, math.nan)

    def key_pressed(self, key):
        if key == ord(" "):
            self.paused = not self.paused
        elif key == ord("h"):
            self.caption = not self.caption


if __name__ == "__main__":
    run_example(Sprites(), W, H, "Sprites")
