"""Camera: the view and projection a ``with camera:`` block draws 3D shapes through."""

import math
from collections.abc import Iterable

from kiln import _state
from kiln.graphics import matrix3d
from kiln.graphics.matrix3d import Matrix4

Vec3 = tuple[float, float, float]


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

    Args:
        position: Where the camera is.
        target: The point it looks at.
        up: Which way is up on screen; any direction not parallel to the line of sight.
        fov: The vertical field of view in degrees.
        near: Distance to the near plane; closer shapes are cut off. Greater than 0.
        far: Distance to the far plane; farther shapes are cut off. Greater than ``near``.

    Attributes:
        position: Where the camera is, as three floats.
        target: The point it looks at, as three floats.
        up: Which way is up on screen, as three floats.
        fov: The vertical field of view in degrees.
        near: Distance to the near plane.
        far: Distance to the far plane.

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
    ) -> None:
        self._position = _vec3(position, "position")
        self._target = _vec3(target, "target")
        self._up = _vec3(up, "up")
        self._fov = self._near = self._far = 0.0
        self._set_lens(fov, near, far)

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
