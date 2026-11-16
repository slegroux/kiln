"""Camera: the view and projection a ``with camera:`` block draws 3D shapes through."""

import math
import weakref
from collections.abc import Iterable

from kiln import _state
from kiln.events import MouseButton, MouseEvent
from kiln.graphics import matrix3d
from kiln.graphics.matrix3d import Matrix4

Vec3 = tuple[float, float, float]

ORBIT_RADIANS_PER_POINT = 0.01  # a drag of one point turns the view by this much
ORBIT_DOLLY_PER_SCROLL = 0.9  # a scroll step multiplies the distance to the target by this
ORBIT_POLE_MARGIN = math.radians(1.0)  # elevation stops this short of straight up or down

# The cameras with ``orbit`` on, as weak references: one mouse hook serves them all, and
# it is in ``_state.mouse_hooks`` only while there is one (so no camera, no listener).
_orbiting: set[weakref.ref] = set()


def _on_mouse(event: MouseEvent, dx: float, dy: float) -> None:
    for ref in tuple(_orbiting):
        camera = ref()
        if camera is not None:
            camera._orbit_event(event, dx, dy)


def _listen(ref: weakref.ref) -> None:
    _orbiting.add(ref)
    if _on_mouse not in _state.mouse_hooks:
        _state.mouse_hooks.append(_on_mouse)


def _forget(ref: weakref.ref) -> None:
    _orbiting.discard(ref)
    if not _orbiting and _on_mouse in _state.mouse_hooks:
        _state.mouse_hooks.remove(_on_mouse)


def _vec3(value: Iterable[float], name: str) -> Vec3:
    """Returns ``value`` as three floats.

    Raises:
        ValueError: ``value`` is not three finite numbers.
    """
    try:
        v = tuple(float(c) for c in value)
    except (TypeError, ValueError):
        raise ValueError(f"Camera {name} takes three numbers (x, y, z), got {value!r}") from None
    if len(v) != 3 or not all(math.isfinite(c) for c in v):
        raise ValueError(f"Camera {name} takes three finite numbers (x, y, z), got {value!r}")
    return v  # pyright: ignore[reportReturnType]


class Camera:
    """A viewpoint onto the 3D shapes drawn inside its ``with`` block.

    Space is right-handed with y up: x points right, y up, z toward the viewer.
    The default camera sits at (0, 0, 600) looking at the origin, so a shape at
    the origin is seen from the front and its x and y match the window's right and up.
    Shapes (``kiln.box``) draw only inside the block; anything drawn after it,
    text and a GUI included, lands on top of the 3D scene::

        cam = kiln.Camera(position=(300, 200, 500))
        with cam:
            kiln.fill("tomato")
            kiln.box(100)
        kiln.text("on top", 10, 20)

    Hidden surfaces are removed by a depth test, and edges are anti-aliased
    with 4x multisampling. One directional light shades the shapes (``kiln.light``).
    Each ``with camera:`` block is a layer: the depth test works inside a block only, so a
    later block draws over an earlier one wherever it has pixels, whatever the distances,
    the same camera or not, and with or without 2D drawn between them. To hide one shape
    behind another, draw both in the same block.

    With ``orbit`` on, the mouse moves the camera, with no code in the sketch: dragging with
    the left button turns ``position`` around ``target``, and the scroll wheel moves it toward
    or away from ``target`` (a drag that starts on a ``kiln.Gui`` panel is the panel's, and
    never orbits)::

        cam = kiln.Camera(orbit=True)

    A drag of one point turns the view by 0.01 radians: a horizontal drag about ``up`` (drag
    right and the scene turns right), a vertical one changes the elevation (drag down and the
    camera rises). The elevation stops 1 degree short of straight up or down, so the view
    never flips. One scroll step multiplies the distance to ``target`` by 0.9 (a scroll of
    ``s`` steps by ``0.9 ** s``, up and away from you moving closer); the distance stays between
    ``near`` and ``far``, so the camera never reaches ``target`` or leaves the far plane.
    Orbiting changes ``position`` only; ``target``, ``up`` and the lens stay.
    Every camera with ``orbit`` on follows the same drag and scroll; turn it off on the ones
    that shouldn't move.

    ``world_to_screen`` finds where a world point appears, to put a label beside it.

    Args:
        position: Where the camera is.
        target: The point it looks at.
        up: Which way is up on screen; any direction not parallel to the line of sight.
        fov: The vertical field of view in degrees.
        near: Distance to the near plane; closer shapes are cut off. Greater than 0.
        far: Distance to the far plane; farther shapes are cut off. Greater than ``near``.
        orbit: Whether the mouse orbits the camera around ``target`` (see above).

    Attributes:
        position: Where the camera is, as three floats.
        target: The point it looks at, as three floats.
        up: Which way is up on screen, as three floats.
        fov: The vertical field of view in degrees.
        near: Distance to the near plane.
        far: Distance to the far plane.
        orbit: Whether the mouse orbits the camera around ``target``. Off by default; while it
            is off the camera listens for nothing.

    Raises:
        ValueError: A vector is not three numbers, ``fov`` is not between 0 and 180
            degrees, or the planes are not finite with ``0 < near < far``.
    """

    def __init__(
        self,
        position: Iterable[float] = (0, 0, 600),
        target: Iterable[float] = (0, 0, 0),
        up: Iterable[float] = (0, 1, 0),
        fov: float = 60.0,
        near: float = 1.0,
        far: float = 10_000.0,
        orbit: bool = False,
    ) -> None:
        self._orbit_ref: weakref.ref | None = None
        self._position = _vec3(position, "position")
        self._target = _vec3(target, "target")
        self._up = _vec3(up, "up")
        self._fov = self._near = self._far = 0.0
        self._set_lens(fov, near, far)
        self.orbit = orbit

    def _set_lens(self, fov: float, near: float, far: float) -> None:
        if not (math.isfinite(fov) and 0.0 < fov < 180.0):
            raise ValueError(f"Camera fov is in degrees between 0 and 180, got {fov}")
        if not (math.isfinite(near) and math.isfinite(far) and 0.0 < near < far):
            raise ValueError(f"Camera needs finite 0 < near < far, got near={near} and far={far}")
        self._fov, self._near, self._far = float(fov), float(near), float(far)

    @property
    def position(self) -> Vec3:
        return self._position

    @position.setter
    def position(self, value: Iterable[float]) -> None:
        self._position = _vec3(value, "position")

    @property
    def target(self) -> Vec3:
        return self._target

    @target.setter
    def target(self, value: Iterable[float]) -> None:
        self._target = _vec3(value, "target")

    @property
    def up(self) -> Vec3:
        return self._up

    @up.setter
    def up(self, value: Iterable[float]) -> None:
        self._up = _vec3(value, "up")

    @property
    def fov(self) -> float:
        return self._fov

    @fov.setter
    def fov(self, value: float) -> None:
        self._set_lens(value, self._near, self._far)

    @property
    def near(self) -> float:
        return self._near

    @near.setter
    def near(self, value: float) -> None:
        self._set_lens(self._fov, value, self._far)

    @property
    def far(self) -> float:
        return self._far

    @far.setter
    def far(self, value: float) -> None:
        self._set_lens(self._fov, self._near, value)

    @property
    def orbit(self) -> bool:
        return self._orbit_ref is not None

    @orbit.setter
    def orbit(self, value: bool) -> None:
        if value and self._orbit_ref is None:
            self._orbit_ref = weakref.ref(self, _forget)
            _listen(self._orbit_ref)
        elif not value and self._orbit_ref is not None:
            _forget(self._orbit_ref)
            self._orbit_ref = None

    def _orbit_event(self, event: MouseEvent, dx: float, dy: float) -> None:
        """Turns or dollies the camera for one mouse event the window passed on."""
        if event.button == MouseButton.LEFT:
            self._turn(-dx * ORBIT_RADIANS_PER_POINT, dy * ORBIT_RADIANS_PER_POINT)
        elif event.scroll_y:
            self._dolly(ORBIT_DOLLY_PER_SCROLL**event.scroll_y)

    def _turn(self, azimuth: float, elevation: float) -> None:
        """Turns ``position`` about ``up`` through ``azimuth``, then raises it by ``elevation``."""
        up = matrix3d._unit(self._up, "camera up")
        offset = [p - t for p, t in zip(self._position, self._target, strict=True)]
        distance = math.sqrt(sum(c * c for c in offset))
        if distance == 0.0:
            return
        along = sum(o * u for o, u in zip(offset, up, strict=True))
        side = [o - along * u for o, u in zip(offset, up, strict=True)]
        reach = math.sqrt(sum(c * c for c in side))
        if reach < 1e-9 * distance:  # straight above or below: any way round will do
            side = list(
                matrix3d._cross(up, (1.0, 0.0, 0.0) if abs(up[0]) < 0.9 else (0.0, 1.0, 0.0))
            )
            reach = math.sqrt(sum(c * c for c in side))
        side = [c / reach for c in side]
        around = matrix3d._cross(up, side)
        cos, sin = math.cos(azimuth), math.sin(azimuth)
        side = [c * cos + a * sin for c, a in zip(side, around, strict=True)]
        limit = math.pi / 2 - ORBIT_POLE_MARGIN
        angle = max(-limit, min(limit, math.atan2(along, reach) + elevation))
        offset = [
            distance * (math.cos(angle) * s + math.sin(angle) * u)
            for s, u in zip(side, up, strict=True)
        ]
        tx, ty, tz = self._target
        self._position = (tx + offset[0], ty + offset[1], tz + offset[2])

    def _dolly(self, factor: float) -> None:
        """Scales the distance to ``target`` by ``factor``, within ``near`` and ``far``."""
        offset = [p - t for p, t in zip(self._position, self._target, strict=True)]
        distance = math.sqrt(sum(c * c for c in offset))
        if distance == 0.0:
            return
        scale = max(self._near, min(self._far, distance * factor)) / distance
        tx, ty, tz = self._target
        self._position = (
            tx + offset[0] * scale,
            ty + offset[1] * scale,
            tz + offset[2] * scale,
        )

    def world_to_screen(self, x: float, y: float, z: float) -> tuple[float, float] | None:
        """Returns where the world point (x, y, z) appears, to put a label beside it.

        The position is in the units 2D drawing uses where you draw after the block: points
        from the window's top-left corner with y down, or, while drawing into an Fbo, that
        Fbo's pixels. It follows the aspect ratio of the window or Fbo being drawn into, and
        the window's pixel ratio changes nothing: the same point is at the same place in
        points. A point outside the view still has a position, off the edge.

        Args:
            x: World x.
            y: World y.
            z: World z.

        Returns:
            ``(sx, sy)``, or None for a point behind the camera (at or behind its plane).

        Raises:
            ValueError: ``position`` and ``target`` coincide, or ``up`` is parallel to
                the line of sight.
        """
        renderer = _state.renderer
        target = renderer.current_target
        width, height = renderer.size if target is None else (target.width, target.height)
        m = self.view_projection(width / height)
        point = (float(x), float(y), float(z), 1.0)
        clip = [sum(m[4 * c + r] * point[c] for c in range(4)) for r in range(4)]
        if clip[3] <= 0.0:
            return None
        return ((clip[0] / clip[3] + 1.0) * 0.5 * width, (1.0 - clip[1] / clip[3]) * 0.5 * height)

    def matrices(self, aspect: float) -> tuple[Matrix4, Matrix4]:
        """Returns ``(view, projection)``, the world to eye and eye to clip matrices.

        Raises:
            ValueError: As for ``view_projection``.
        """
        view = matrix3d.look_at(self._position, self._target, self._up)
        projection = matrix3d.perspective(math.radians(self._fov), aspect, self._near, self._far)
        return view, projection

    def view_projection(self, aspect: float) -> Matrix4:
        """Returns the matrix taking a world point to clip space, for a window ``aspect`` wide.

        Raises:
            ValueError: ``position`` and ``target`` coincide, or ``up`` is parallel to
                the line of sight.
        """
        view = matrix3d.look_at(self._position, self._target, self._up)
        projection = matrix3d.perspective(math.radians(self._fov), aspect, self._near, self._far)
        return matrix3d.multiply(projection, view)

    def __enter__(self) -> "Camera":
        _state.renderer.begin_scene(self)
        return self

    def __exit__(self, *exc) -> None:
        _state.renderer.end_scene()
