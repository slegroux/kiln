"""Custom shapes: winding rules, curves, beziers and holes.

Ported from openFrameworks, MIT:
https://github.com/openframeworks/openFrameworks/tree/master/examples/graphics/polygonExample
Copyright (c) 2025 - openFrameworks Community; see NOTICE in this directory.

Move the mouse over the star (c) to change its shape. Drag the points of the
curve (f) to reshape it.

Run: uv run python examples/02_polygon.py [--frames N]
"""

import math

from _common import run_example

import kiln


class Handle:
    """A draggable curve point."""

    def __init__(self, x, y):
        self.x, self.y, self.radius = x, y, 4
        self.over = False
        self.dragging = False

    def hit(self, x, y):
        return math.hypot(x - self.x, y - self.y) < self.radius


class PolygonExample(kiln.App):
    def setup(self):
        kiln.background(255, 255, 255)
        kiln.clock.target_fps = 60
        points = [
            (326, 209),
            (306, 279),
            (265, 331),
            (304, 383),
            (374, 383),
            (418, 309),
            (345, 279),
        ]
        self.handles = [Handle(x, y) for x, y in points]

    def draw(self):
        kiln.stroke(None)
        kiln.fill("#e0be21")

        # (a) a star with the default odd winding rule
        kiln.winding(kiln.PolyWindingMode.ODD)
        with kiln.shape():
            for x, y in [(200, 135), (15, 135), (165, 25), (105, 200), (50, 25)]:
                kiln.vertex(x, y)

        # (b) the same star with the nonzero winding rule
        kiln.fill("#b5de10")
        kiln.winding(kiln.PolyWindingMode.NONZERO)
        with kiln.shape():
            for x, y in [(400, 135), (215, 135), (365, 25), (305, 200), (250, 25)]:
                kiln.vertex(x, y)

        # (c) a star built from the mouse position
        x_pct = kiln.mouse.x / kiln.window.width
        y_pct = kiln.mouse.y / kiln.window.height
        n_tips = int(5 + x_pct * 60)
        n_star_pts = n_tips * 2
        angle_change = math.tau / n_star_pts
        inner_radius = y_pct * 80
        outer_radius = 80
        origin_x, origin_y = 525, 100
        angle = 0.0

        kiln.fill("#a16bca")
        with kiln.shape():
            for i in range(n_star_pts):
                r = inner_radius if i % 2 == 0 else outer_radius
                kiln.vertex(origin_x + r * math.cos(angle), origin_y + r * math.sin(angle))
                angle += angle_change

        # (d) a polygon of random points: lots of self-intersection
        kiln.fill("#0cb0b6")
        kiln.winding(kiln.PolyWindingMode.ODD)
        with kiln.shape():
            for _ in range(10):
                kiln.vertex(kiln.random(650, 850), kiln.random(20, 200))

        # (e) a spiral that breathes with time
        with kiln.transform():
            kiln.translate(100, 300)
            kiln.fill("#ff2220")
            kiln.fill("#ff2220")
            kiln.winding(kiln.PolyWindingMode.ODD)
            with kiln.shape(close=True):
                angle_step = math.tau / (100.0 + math.sin(kiln.clock.time / 5.0) * 60)
                radius = 0.0
                for i in range(200):
                    kiln.vertex(
                        radius * math.cos(i * angle_step), radius * math.sin(i * angle_step)
                    )
                    radius += 0.5

        # (f) a Catmull-Rom curve through the handles. The first and last
        # points are repeated so the curve passes through them.
        kiln.fill("#2bdbe6")
        with kiln.shape():
            last = len(self.handles) - 1
            for i, h in enumerate(self.handles):
                if i == 0:
                    kiln.curve_vertex(h.x, h.y)
                    kiln.curve_vertex(h.x, h.y)
                elif i == last:
                    kiln.curve_vertex(h.x, h.y)
                    kiln.curve_vertex(self.handles[0].x, self.handles[0].y)
                    kiln.curve_vertex(self.handles[0].x, self.handles[0].y)
                else:
                    kiln.curve_vertex(h.x, h.y)

        # A faint outline of the same polygon, and the handles.
        kiln.enable_alpha_blending()
        kiln.fill(None)
        kiln.stroke(0, 0, 0, 40)
        with kiln.shape(close=True):
            for h in self.handles:
                kiln.vertex(h.x, h.y)

        handle = (0, 0, 0, 80)
        for h in self.handles:
            # Filled when the mouse is over it, outlined otherwise.
            kiln.fill(handle if h.over else None)
            kiln.stroke(None if h.over else handle)
            kiln.circle(h.x, h.y, 4)
        kiln.disable_alpha_blending()

        # (g) a bezier whose control points move
        t = kiln.clock.time
        x0, y0 = 500, 300
        x1, y1 = 550 + 50 * math.cos(t), 300 + 100 * math.sin(t / 3.5)
        x2, y2 = 600 + 30 * math.cos(t * 2.0), 300 + 100 * math.sin(t)
        x3, y3 = 650, 300

        kiln.stroke(None)
        kiln.fill("#ff9933")
        with kiln.shape():
            kiln.vertex(x0, y0)
            kiln.bezier_vertex(x1, y1, x2, y2, x3, y3)

        kiln.enable_alpha_blending()
        kiln.fill(0, 0, 0, 40)
        for x, y in [(x0, y0), (x1, y1), (x2, y2), (x3, y3)]:
            kiln.circle(x, y, 4)
        kiln.disable_alpha_blending()

        # (h) next_contour makes a hole
        kiln.fill("#d3ffd3")
        kiln.rect(80, 480, 140, 70)
        kiln.fill("#ff00ff")
        with kiln.shape(close=True):
            for x, y in [(100, 500), (180, 550), (100, 600)]:
                kiln.vertex(x, y)
            kiln.next_contour(True)
            for x, y in [(120, 520), (160, 550), (120, 580)]:
                kiln.vertex(x, y)

        # (i) winding rules combine contours, a little like CSG
        kiln.fill(None)
        kiln.stroke("#ff00ff")
        with kiln.transform():
            for mode in (
                kiln.PolyWindingMode.ODD,
                kiln.PolyWindingMode.NONZERO,
                kiln.PolyWindingMode.ABS_GEQ_TWO,
            ):
                kiln.winding(mode)
                with kiln.shape(close=True):
                    for x, y in [(300, 500), (380, 550), (300, 600)]:
                        kiln.vertex(x, y)
                    kiln.next_contour(True)
                    for i in range(20):
                        a = i / 19.0 * math.tau
                        kiln.vertex(340 + 30 * math.cos(a), 550 + 30 * math.sin(a))
                kiln.translate(100, 0)

        kiln.stroke("#000000")
        labels = [
            ("(a) star\nwinding rule odd", 20, 210),
            ("(b) star\nwinding rule nonzero", 220, 210),
            ("(c) dynamically\ncreated shape", 420, 210),
            ("(d) random points\npoly", 670, 210),
            ("(e) fun with sin/cos", 20, 410),
            ("(f) curve_vertex\nuses catmull rom\nto make curved shapes", 220, 410),
            ("(g) bezier_vertex\nuses bezier to draw curves", 460, 410),
            ("(h) next_contour\nallows for holes", 20, 610),
            (
                "(i) next_contour\ncan even be used for CSG operations\n"
                "such as union and intersection",
                260,
                620,
            ),
        ]
        for text, x, y in labels:
            with kiln.style(fill="#000000"):
                kiln.text(text, x, y)

    def mouse_moved(self, x, y):
        for h in self.handles:
            h.over = h.hit(x, y)

    def mouse_dragged(self, x, y, button):
        for h in self.handles:
            if h.dragging:
                h.x, h.y = x, y

    def mouse_pressed(self, x, y, button):
        for h in self.handles:
            h.dragging = h.hit(x, y)

    def mouse_released(self, x, y, button):
        for h in self.handles:
            h.dragging = False


if __name__ == "__main__":
    run_example(PolygonExample(), 1024, 768, "polygon example")
