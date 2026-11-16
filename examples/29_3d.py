"""A sky of spheres around a lit, textured stage: the 3D camera and everything drawn through it.

Everything 3D is drawn inside ``with cam:``, with a ``kiln.Camera``. Boxes, spheres,
a plane and a cylinder take the 3D transforms (``translate``, ``rotate(angle, axis=)``,
``scale``) and one light. A texture painted with 2D calls wraps a sphere and a torus
built as a ``kiln.Mesh``. ``kiln.spheres`` draws 6,000 stars in one call, and
``kiln.lines`` a helix. Text is 2D, so it is drawn after the block, over the scene, at the
spots ``cam.world_to_screen`` gives for the 3D points it labels.

Mouse  drag orbit   scroll zoom

Run: uv run python examples/29_3d.py [--frames N]
"""

import math

import numpy as np
from _common import run_example

import kiln

W, H = 1100, 700
STARS = 6000


def hsb(hue, saturation=0.75, brightness=0.95):
    """A Color from a hue that wraps at 1 and a saturation and brightness from 0 to 1."""
    return kiln.Color.from_hsb(hue % 1 * 255, saturation * 255, brightness * 255)


def torus(major=1.0, minor=0.38, around=64, across=24):
    """A torus of ``major`` and ``minor`` radii, as a Mesh with normals and texture coordinates."""
    u, v = np.meshgrid(
        np.linspace(0, math.tau, around, endpoint=False),
        np.linspace(0, math.tau, across, endpoint=False),
        indexing="ij",
    )
    normals = np.stack([np.cos(v) * np.cos(u), np.sin(v), np.cos(v) * np.sin(u)], -1)
    ring = np.stack([major * np.cos(u), np.zeros_like(u), major * np.sin(u)], -1)
    vertices = (ring + minor * normals).reshape(-1, 3)
    i, j = np.meshgrid(np.arange(around), np.arange(across), indexing="ij")
    a = i * across + j
    b = (i + 1) % around * across + j
    c = (i + 1) % around * across + (j + 1) % across
    d = i * across + (j + 1) % across
    triangles = np.concatenate(
        [np.stack([a, c, b], -1).reshape(-1, 3), np.stack([a, d, c], -1).reshape(-1, 3)]
    )
    uv = np.stack([u / math.tau, v / math.tau], -1).reshape(-1, 2)
    return kiln.Mesh(
        vertices=vertices,
        normals=normals.reshape(-1, 3),
        tex_coords=uv,
        indices=triangles.ravel(),
        mode=kiln.PrimitiveMode.TRIANGLES,
    )


class Stage(kiln.App):
    def setup(self):
        kiln.background(9, 11, 20)
        self.cam = kiln.Camera(position=(520, 330, 760), target=(0, -30, 0), orbit=True)
        self.paint = kiln.Fbo(512, 256)  # painted with 2D calls, wrapped round a sphere
        self.torus = torus()
        rng = np.random.default_rng(1)
        self.arm = rng.integers(0, 3, STARS)  # which of three spiral arms a star is on
        self.reach = rng.uniform(0, 1, STARS) ** 0.6  # how far out along it
        self.jitter = rng.normal(0, 1, (STARS, 3))
        self.size = rng.uniform(1.5, 5.0, STARS)
        hue = (self.arm / 3 + self.reach * 0.25) % 1
        self.star_color = np.array([tuple(hsb(h, 0.55, 1.0)) for h in hue])
        self.t = 0.0

    def update(self):
        self.t += 1 / 60

    def paint_texture(self):
        t = self.t
        with self.paint:
            kiln.stroke(None)
            for i in range(16):
                kiln.fill(hsb(i / 16 + t * 0.05))
                kiln.rect(i * 32, 0, 32, 256)
            kiln.fill(255, 255, 255, 210)
            for i in range(9):
                kiln.circle((i * 64 + t * 40) % 512, 128 + 70 * math.sin(t * 1.3 + i), 18)

    def draw(self):
        t = self.t
        self.paint_texture()
        labels = []
        with self.cam:
            # A floor: a plane turned to lie flat.
            with kiln.transform():
                kiln.translate(0, -210, 0)
                kiln.rotate(-math.pi / 2, axis=(1, 0, 0))
                kiln.fill(52, 60, 88)
                kiln.plane(1500)

            # Axes, and a helix: 3D lines keep their width on screen near and far.
            origin = (-560, -205, -560)
            for name, axis, rgb in (
                ("x", (1, 0, 0), (255, 90, 90)),
                ("y", (0, 1, 0), (110, 255, 130)),
                ("z", (0, 0, 1), (110, 160, 255)),
            ):
                end = tuple(o + 220 * a for o, a in zip(origin, axis, strict=True))
                kiln.stroke(*rgb, width=3)
                kiln.line(*origin, *end)
                labels.append((name, end))
            s = np.linspace(0, 1, 400)
            helix = np.stack(
                [
                    330 * np.cos(s * 10 * math.pi + t),
                    -200 + 520 * s,
                    330 * np.sin(s * 10 * math.pi + t),
                ],
                -1,
            )
            ramp = np.array([tuple(hsb(x, 0.5, 1.0)) for x in s[:-1]])
            kiln.stroke(255, width=2)
            kiln.lines(helix[:-1], helix[1:], ramp)
            kiln.stroke(None)

            # Six thousand stars in one call, and a ring of boxes in another.
            angle = self.arm * math.tau / 3 + self.reach * 5.0 + t * (0.5 - 0.35 * self.reach)
            radius = 110 + 470 * self.reach
            stars = np.stack(
                [
                    radius * np.cos(angle),
                    150 + 26 * np.sin(self.reach * 9 - t * 2),
                    radius * np.sin(angle),
                ],
                -1,
            ) + self.jitter * (4 + 18 * self.reach[:, None])
            kiln.spheres(stars, self.size, self.star_color, detail=8)
            ring_angle = np.linspace(0, math.tau, 400, endpoint=False) + t * 0.2
            ring = np.stack(
                [
                    640 * np.cos(ring_angle),
                    -190 + 20 * np.sin(ring_angle * 6 + t * 2),
                    640 * np.sin(ring_angle),
                ],
                -1,
            )
            heights = 20 + 16 * np.sin(ring_angle * 6 + t * 2) ** 2
            sizes = np.stack([np.full(400, 14.0), heights, np.full(400, 14.0)], -1)
            kiln.boxes(ring, sizes, [255, 190, 90])

            # A sphere wrapped in the texture painted above.
            kiln.fill(255)
            with kiln.transform():
                kiln.translate(0, -70, 0)
                kiln.rotate(t * 0.4, axis=(0, 1, 0))
                with self.paint.texture:
                    kiln.sphere(105, detail=48)
            labels.append(("textured sphere", (0, 55, 0)))

            # Our own mesh, twice: tinted, and wearing the texture.
            with kiln.transform():
                kiln.translate(-330, -60, 120)
                kiln.rotate(t * 0.7, axis=(1, 0.3, 0))
                kiln.scale(90)
                kiln.tint(255, 150, 70)
                self.torus.draw()
            labels.append(("Mesh", (-330, 80, 120)))
            with kiln.transform():
                kiln.translate(330, -60, 120)
                kiln.rotate(-t * 0.6, axis=(0.2, 1, 0.4))
                kiln.scale(90)
                kiln.tint(255)
                with self.paint.texture:
                    self.torus.draw()

            # The other primitives, each turning about its own axis.
            for k, (x, shape, args) in enumerate(
                ((-150, kiln.box, (60,)), (0, kiln.sphere, (36,)), (150, kiln.cylinder, (26, 80)))
            ):
                with kiln.transform():
                    kiln.translate(x, -160, 330)
                    kiln.rotate(t * 0.8 + k, axis=(0.3, 1, 0.2))
                    kiln.fill(hsb(0.02 + k * 0.3, 0.7, 1.0))
                    shape(*args)

            # Without the light, a shape shows its flat colour.
            with kiln.style():
                kiln.light(None)
                with kiln.transform():
                    kiln.translate(0, 290, 0)
                    kiln.rotate(t, axis=(1, 1, 0))
                    kiln.fill(255, 215, 80)
                    kiln.box(40)
            labels.append(("light(None)", (0, 330, 0)))

            # Drawn last, so what is behind it shows through.
            with kiln.transform():
                kiln.translate(0, -70, 0)
                kiln.fill(120, 190, 255, 45)
                kiln.sphere(150, detail=40)

        # After the block it is 2D again: labels at the screen spots of 3D points, and text.
        kiln.fill(255)
        for name, point in labels:
            at = self.cam.world_to_screen(*point)
            if at is not None:
                kiln.text(name, at[0] + 6, at[1])
        kiln.fill(0, 0, 0, 150)
        kiln.rect(0, 0, W, 60)
        kiln.fill(255)
        kiln.text("Kiln 3D.  Drag to orbit, scroll to zoom.", 20, 26)
        kiln.fill(170, 190, 255)
        kiln.text(
            f"{STARS:,} spheres and 400 boxes in two calls | 3D lines | Mesh | texture | labels",
            20,
            48,
        )


if __name__ == "__main__":
    run_example(Stage(), W, H, "Kiln 3D")
