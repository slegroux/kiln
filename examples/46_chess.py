"""Chess pieces in brass, steel, copper and lacquer fall on a marble board.

    uv run --with mujoco python examples/46_chess.py

Drag to orbit, scroll to zoom, space drops them again. MuJoCo, which Kiln does not need, moves
the pieces; assets/pieces.glb holds their shapes and materials; Kiln draws. ``--frames 300``
draws that many as fast as they come, then prints the rate.
"""

import sys
import time
from pathlib import Path

import mujoco
import numpy as np

import kiln

PIECES = Path(__file__).parent / "assets" / "pieces.glb"
HOW_MANY = {"pawn": 22, "rook": 10, "bishop": 10, "queen": 7, "king": 7}
STEP = 1 / 240
AGAIN = 16.0  # seconds between drops
SURFACE = {"density": 400, "friction": (0.45, 0.01, 0.002), "solref": (0.012, 0.8)}
WIDEST = 2200  # pixels: a Retina window has more, for little more to see


def physics(models):
    """A MuJoCo world with a floor and every piece in the air, and each piece's name."""
    spec = mujoco.MjSpec()
    spec.option.timestep, spec.option.gravity = STEP, (0, -9.81, 0)
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    floor = spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=(14, 14, 0.1))
    floor.quat, floor.friction = (0.7071, -0.7071, 0, 0), (0.5, 0.01, 0.001)  # it faced z
    for name, model in models.items():  # three convex slices each, so a neck stays a neck
        v, top = model.vertices, model.vertices[:, 1].max()
        for k, (low, high) in enumerate(((0, 0.27), (0.24, top * 0.62), (top * 0.58, top))):
            part = v[(v[:, 1] >= low - 1e-6) & (v[:, 1] <= high + 1e-6)]
            spec.add_mesh(name=f"{name}{k}", uservert=part.ravel(), maxhullvert=40)
    rng = np.random.default_rng(3)
    names = rng.permutation([name for name, n in HOW_MANY.items() for _ in range(n)])
    for i, name in enumerate(names):  # five columns, so no two start inside each other
        t = 2 * np.pi * (i * 2 % 5) / 5 + rng.uniform(-0.05, 0.05)
        at = (2.2 * np.cos(t), 3 + 0.52 * i, 2.2 * np.sin(t))
        body = spec.worldbody.add_body(pos=at, quat=rng.normal(size=4))
        body.add_freejoint()
        for k in range(3):
            body.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f"{name}{k}", **SURFACE)
    world = spec.compile()
    world.dof_damping.reshape(-1, 6)[:, :3] = world.body_mass[1:, None] * 9.81 / 9  # air
    return world, mujoco.MjData(world), names


def marble(squares=8, side=160):
    """A chequered picture, veined, that repeats."""
    n, rng = squares * side, np.random.default_rng(1)
    f = np.hypot(np.fft.fftfreq(n)[:, None], np.fft.fftfreq(n)) + 1.5 / n
    noise = [np.fft.ifft2(np.fft.fft2(rng.normal(size=(n, n))) / f**1.7).real for _ in range(2)]
    cloud, veins = (z / z.std() for z in noise)
    vein = np.exp(-np.abs(veins) * 14)[..., None]
    y, x = np.mgrid[:n, :n]
    dark = ((x // side + y // side) % 2)[..., None]
    ivory = (188, 178, 162) + 7 * cloud[..., None] - vein * (52, 50, 46)
    black = (27, 29, 30) + 3 * cloud[..., None] + vein * (62, 58, 50)
    joint = (np.minimum(x % side, y % side) < 2)[..., None]
    picture = np.where(dark, black, ivory) * np.where(joint, 0.45, 1)
    texture = kiln.Texture(n, n)
    texture.upload(np.dstack([picture.clip(0, 255), np.full((n, n), 255)]).astype(np.uint8))
    texture.wrap, texture.mipmaps = "repeat", True
    return texture


def board(size=24, n=48):
    """The floor, which fades out with distance."""
    x, z = (a.ravel() for a in np.meshgrid(*[np.linspace(-size, size, n + 1)] * 2))
    alpha = 225 * np.clip((size - 1 - np.hypot(x, z)) / (size - 9), 0, 1) ** 1.5
    i = (np.arange(n)[:, None] * (n + 1) + np.arange(n)).ravel()
    corners = np.stack([i, i + n + 2, i + 1, i, i + n + 1, i + n + 2], 1)
    return kiln.Vbo(
        vertices=np.stack([x, 0 * x, z], 1),
        normals=np.tile((0.0, 1.0, 0.0), (len(x), 1)),
        tex_coords=np.stack([x, z], 1) / 8,
        colors=np.stack([0 * x + 255] * 3 + [alpha], 1),
        indices=corners.ravel(),
    )


class Chess(kiln.App):
    def __init__(self, step=None):
        self.step, self.times = step, []

    def setup(self):
        self.pieces = {n: kiln.Model(PIECES, n) for n in HOW_MANY}
        self.world, self.data, self.names = physics(self.pieces)
        self.board, self.marble = board(), marble()
        self.camera = kiln.Camera((4.9, 2.5, 7.9), (0, 0.7, 0), fov=30, near=0.5, orbit=True)
        w, h = kiln.window.pixel_size
        fit = min(1, WIDEST / w)
        self.picture = kiln.Fbo(round(w * fit), round(h * fit))
        self.picture.fx = [kiln.Bloom(threshold=0.85, radius=22, strength=0.25)]
        self.drop()

    def drop(self):
        mujoco.mj_resetData(self.world, self.data)
        self.data.qvel.reshape(-1, 6)[:, 3:] = np.random.default_rng(4).normal(size=(56, 3)) * 1.5
        mujoco.mj_forward(self.world, self.data)  # a reset leaves the turns at zero
        self.clock = 0.0

    def key_pressed(self, key):
        if key == ord(" "):
            self.drop()

    def update(self):
        self.times.append(time.perf_counter())
        self.clock += (dt := self.step or min(kiln.clock.dt, 0.05))
        while self.data.time < self.clock:
            mujoco.mj_step(self.world, self.data)
        if self.clock > AGAIN:
            self.drop()
        x, y, z = self.camera.position  # a slow drift round the board
        turned = complex(x, z) * np.exp(-0.05j * dt)
        self.camera.position = (turned.real, y, turned.imag)

    def draw_pieces(self):
        for name, model in self.pieces.items():
            these = np.flatnonzero(self.names == name) + 1
            model.draw(self.data.xpos[these], turn=self.data.xquat[these])

    def draw(self):
        with self.picture:
            kiln.background(9, 9, 11)
            kiln.environment("studio")
            with self.camera:  # what the polished floor mirrors: everything again, upside down
                kiln.light(0.62, 1, 0.5, (255, 238, 215))
                kiln.scale(1, -1, 1)
                self.draw_pieces()
            with self.camera:
                kiln.light(0.62, -1, 0.5, (255, 238, 215), shadow=0.15)
                self.draw_pieces()
                kiln.material(metal=0, rough=0.12)
                with self.marble:
                    self.board.draw()
        self.picture.draw(0, 0, *kiln.window.size)


if __name__ == "__main__":
    frames = int(sys.argv[2]) if sys.argv[1:2] == ["--frames"] else None
    app = Chess(step=1 / 60 if frames else None)
    kiln.run(app, 1600, 900, title="Chess", vsync=not frames, frames=frames)
    if frames:
        print(f"{1 / np.median(np.diff(app.times)):.0f} frames a second")
