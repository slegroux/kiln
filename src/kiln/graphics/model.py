"""Model: a 3D model with its own colours and materials, read from a glTF file."""

from os import PathLike

import numpy as np
from numpy.typing import ArrayLike

from kiln import _state
from kiln.graphics import bulk, gltf
from kiln.graphics._style import _RGBA
from kiln.graphics.realistic import Maps, Surface
from kiln.graphics.texture import Texture
from kiln.graphics.vbo import Vbo


def _texture(pictures: dict, picture: np.ndarray | None) -> Texture | None:
    """The Texture of a file's picture, one for all the parts that use it."""
    if picture is None:
        return None
    texture = pictures.get(id(picture))
    if texture is None:
        texture = pictures[id(picture)] = Texture(picture.shape[1], picture.shape[0])
        texture.upload(picture)
        texture.wrap = "repeat"
        texture.mipmaps = True
    return texture


class Model:
    """A 3D model from a file, with its own colours, pictures and materials.

    Make it once, in ``setup``, and draw it inside ``with camera:``::

        def setup(self):
            self.camera = kiln.Camera()
            self.king = kiln.Model("king.glb")

        def draw(self):
            kiln.environment("studio")
            with self.camera:
                kiln.scale(100)       # most models are a few units tall
                self.king.draw()

    Kiln reads glTF 2.0, the format most 3D programs save: a ``.glb`` file, or a ``.gltf`` one
    with its files beside it. Of each material it takes the colour, how metallic and how rough
    it is, and the pictures of all three and of the surface's bumps. Those show under a
    ``kiln.environment``; without one the model has its colours, in the plain shading. It does
    not read animation, skins, lights or cameras, nor files with compressed meshes. For
    triangles alone, or a shape to edit, load an .obj or .ply file into a ``Mesh``.

    Args:
        path: The .glb or .gltf file.
        name: Only the node with this name, and what hangs from it, moved to the origin: for a
            file that holds several things. None, the default, is the whole scene.

    Attributes:
        vertices: Every vertex, an ``(n, 3)`` array: its size and shape, for a physics engine.

    Raises:
        OSError: The file can't be read.
        ValueError: It isn't a model Kiln can read, or has no node called ``name``.
        RuntimeError: Made before the app is running (make it in ``setup``).

    See also: ``Mesh``, ``material``, ``environment``, ``Camera``.
    """

    def __init__(self, path: str | PathLike, name: str | None = None) -> None:
        self._parts: list[tuple[Vbo, Texture | None, _RGBA, Surface]] = []
        parts = gltf.read(path, name)
        self.vertices = np.concatenate([p.vertices for p in parts])
        pictures = {}
        for p in parts:
            vbo = Vbo(
                vertices=p.vertices,
                normals=p.normals,
                tex_coords=p.tex_coords,
                colors=p.colors,
                indices=p.indices,
            )
            maps = None
            if p.rough_picture is not None or p.bump_picture is not None:
                maps = Maps(
                    _texture(pictures, p.rough_picture), _texture(pictures, p.bump_picture), p.bump
                )
            surface = Surface(p.metal, p.rough, maps)
            self._parts.append((vbo, _texture(pictures, p.picture), p.color, surface))

    def draw(self, xyz: ArrayLike | None = None, turn: ArrayLike | None = None) -> None:
        """Draws the model at the current 3D transform, times the ``tint``.

        With ``xyz`` it draws many copies, as fast as one: each material is one draw call.
        ``body.xpos`` and ``body.xquat`` of a physics engine fit as they are::

            self.king.draw(positions, turn=quaternions)

        Args:
            xyz: Where each copy goes, an array of shape (n, 3). None, the default, is one
                copy at the current transform.
            turn: How each copy is turned: an array of shape (n, 4), a quaternion
                ``(w, x, y, z)`` per copy, or one for them all. None, the default, turns none.

        Raises:
            ValueError: ``xyz`` or ``turn`` has the wrong shape.
            RuntimeError: Not inside ``with camera:``, the model was released, or a material
                (``with shader:``) is active.
        """
        r = _state.renderer
        if r._scene is None:
            raise RuntimeError("a Model draws inside `with camera:`; draw it in its block")
        if not self._parts:
            raise RuntimeError("this Model was released; make it again to draw it")
        places = np.zeros((1, 3)) if xyz is None else bulk._points3("xyz", xyz)
        records = bulk.scene_records(places, np.ones_like(places), turn, r.style._tint_rgba)
        if not len(records):
            return
        tint = records[:, 16:].copy()
        for vbo, texture, color, surface in self._parts:
            records[:, 16:] = tint * color
            r.scene_model_draw(vbo, texture, surface, records)

    def release(self) -> None:
        """Frees the model's GPU memory; drawing it again raises. Garbage collection does too."""
        for vbo, texture, _, surface in self._parts:
            vbo.release()
            for t in (texture, *(surface.maps or ())[:2]):
                if t is not None:
                    t.release()
        self._parts = []
