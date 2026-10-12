"""Mesh: vertices, colours, texture coordinates and indices drawn in one call, like oF's ofMesh."""

import re
import warnings
from collections.abc import Iterable
from os import PathLike
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike

from kiln import _state
from kiln._modes import Mode
from kiln.graphics import mesh_io, tessellate
from kiln.graphics.bulk import _block
from kiln.graphics.matrix import IDENTITY
from kiln.graphics.renderer import KIND_CIRCLE, KIND_LINE, MESH, STROKE_FILL, TMESH


class PrimitiveMode(Mode):
    """How a mesh's vertices form shapes. Equivalent to ofPrimitiveMode.

    ``"lines"`` works as well as ``PrimitiveMode.LINES``.

    - ``TRIANGLES``: every three vertices are a triangle, the default.
    - ``TRIANGLE_STRIP``: each vertex after the first two makes a triangle with the previous two.
    - ``TRIANGLE_FAN``: each vertex after the first two makes a triangle with the first vertex
      and the previous one.
    - ``LINES``: every two vertices are a line segment.
    - ``LINE_STRIP``: a connected polyline through the vertices.
    - ``LINE_LOOP``: a polyline that closes back to the first vertex.
    - ``POINTS``: a dot at each vertex.
    """

    __module__ = "kiln"  # documented and pickled as kiln.PrimitiveMode

    TRIANGLES = "triangles"
    TRIANGLE_STRIP = "triangle_strip"
    TRIANGLE_FAN = "triangle_fan"
    LINES = "lines"
    LINE_STRIP = "line_strip"
    LINE_LOOP = "line_loop"
    POINTS = "points"


# The modes' values, for typing; tests/test_modes.py checks they match the enum.
PrimitiveModeValue = Literal[
    "triangles", "triangle_strip", "triangle_fan", "lines", "line_strip", "line_loop", "points"
]


class _Column:
    """One attribute of a mesh: python-list appends and numpy setters over one (n, cols) array."""

    __slots__ = ("_array", "_pending", "cols", "dtype")

    def __init__(self, cols: int, dtype) -> None:
        self.cols = cols
        self.dtype = dtype
        self._array = np.empty((0, cols), dtype)
        self._pending: list = []

    def __len__(self) -> int:
        return len(self._array) + len(self._pending) // self.cols

    def append(self, *values: float) -> None:
        self._pending.extend(values)

    def set(self, array) -> None:
        self._array = array
        self._pending = []

    def clear(self) -> None:
        self.set(np.empty((0, self.cols), self.dtype))

    def get(self) -> np.ndarray:
        if self._pending:
            tail = np.array(self._pending, self.dtype).reshape(-1, self.cols)
            self._array = np.concatenate((self._array, tail))
            self._pending = []
        return self._array


# The vertex inputs a raw shader gets from a mesh's own data, and the methods that set them.
_BUILT_IN_INPUTS = {
    "position": "set_vertices (Mesh) or upload_vertices (Vbo)",
    "color": "set_colors (Mesh) or upload_colors (Vbo)",
    "normal": "set_normals (Mesh) or upload_normals (Vbo)",
    "texcoord": "set_tex_coords (Mesh) or upload_tex_coords (Vbo)",
}
_GLSL_NAME = re.compile(r"[A-Za-z_]\w*\Z")


def _as_array(name: str, values, cols: tuple[int, ...], dtype) -> np.ndarray:
    array = np.array(values, dtype)  # always a copy: the mesh owns its data
    if array.ndim != 2 or array.shape[1] not in cols:
        want = " or ".join(str(c) for c in cols)
        raise ValueError(f"{name} needs an (n, {want}) array, got shape {array.shape}")
    return array


class Mesh:
    """Vertices with optional colours, uv, normals, attributes and indices. Equivalent to ofMesh.

    Build it incrementally with ``add_vertex`` and friends, or in one call from
    numpy arrays::

        mesh = kiln.Mesh(vertices=xy, colors=rgb, indices=tri, mode=kiln.PrimitiveMode.TRIANGLES)
        mesh.draw()

    Triangle modes are filled, with colours interpolated across each triangle
    and uv sampling the texture bound with ``with texture:``. Triangles are
    not anti-aliased (oF relies on MSAA). ``LINES``, ``LINE_STRIP`` and
    ``LINE_LOOP`` are stroked ``stroke(width=)`` points wide
    whatever the transform, and ``POINTS`` are anti-aliased dots as wide as
    the line width. ``draw_wireframe`` strokes the triangle edges. Wireframes
    and line modes use the ``tint`` colour, not the stroke colour.
    Vertices are in the current transform's local coordinates, applied when
    ``draw`` is called. z is stored but ignored in 2D. A mesh is cheap to
    redraw every frame (10,000 triangles take about a millisecond).

    Colours are 0-255 like ``fill``, and are multiplied by the ``tint`` when
    drawn, so ``tint(255, 128)`` fades a mesh. A mesh with no colours is drawn
    in the tint. Texture coordinates are
    normalised: (0, 0) is the texture's top-left corner and (1, 1) its
    bottom-right. A line or point mode with colours uses each segment's first
    vertex colour; strips and loops with colours have no mitred joins.

    Normals and named attributes (``set_attribute("age", ages)``) are for raw
    shaders (``Shader.load``): under one, the mesh is drawn as ``Vbo(mesh)``
    and each reaches the vertex input of the same name (``in vec3 normal;``,
    ``in float age;``). Kiln's own drawing ignores them, and z, since it is 2D.
    ``load`` reads .obj and .ply files.

    Args:
        vertices: Optional (n, 2) or (n, 3) array of positions.
        colors: Optional (n, 3) or (n, 4) array, 0-255.
        tex_coords: Optional (n, 2) array of normalised uv.
        indices: Optional integer array of vertex indices, any shape.
        mode: How the vertices form shapes.
        normals: Optional (n, 3) array of normals.
        attributes: Optional named per-vertex attributes, ``{name: array}``
            (see ``set_attribute``).

    Attributes:
        mode: The PrimitiveMode.
    """

    def __init__(
        self,
        vertices: ArrayLike | None = None,
        colors: ArrayLike | None = None,
        tex_coords: ArrayLike | None = None,
        indices: ArrayLike | None = None,
        mode: PrimitiveMode | PrimitiveModeValue = PrimitiveMode.TRIANGLES,
        normals: ArrayLike | None = None,
        attributes: dict | None = None,
    ) -> None:
        self.mode = PrimitiveMode(mode)
        self._vertices = _Column(3, np.float32)
        self._colors = _Column(4, np.float32)
        self._tex_coords = _Column(2, np.float32)
        self._normals = _Column(3, np.float32)
        self._indices = _Column(1, np.int64)
        self._attributes = {}  # name -> (n,) or (n, k) array, float32, int32 or uint32
        if normals is not None:
            self.set_normals(normals)
        for name, data in (attributes or {}).items():
            self.set_attribute(name, data)
        if vertices is not None:
            self.set_vertices(vertices)
        if colors is not None:
            self.set_colors(colors)
        if tex_coords is not None:
            self.set_tex_coords(tex_coords)
        if indices is not None:
            self.set_indices(indices)

    # --- Builders ---------------------------------------------------------------

    def add_vertex(self, x: float, y: float, z: float = 0.0) -> None:
        """Appends a vertex. Equivalent to ofMesh::addVertex.

        Args:
            x: Position x.
            y: Position y.
            z: Position z, stored and ignored in 2D.
        """
        self._vertices.append(x, y, z)

    def add_vertices(self, xy: ArrayLike) -> None:
        """Appends many vertices. Equivalent to ofMesh::addVertices.

        Args:
            xy: An (n, 2) or (n, 3) array.
        """
        self.set_vertices(np.concatenate((self.get_vertices(), self._vertices_from(xy))))

    def add_color(self, color: Iterable[float] | float) -> None:
        """Appends a vertex colour. Equivalent to ofMesh::addColor.

        Args:
            color: A ``kiln.Color`` or an (r, g, b[, a]) sequence, 0-255; a
                single number is a gray.
        """
        c = tuple(color) if hasattr(color, "__iter__") else (color, color, color)
        self._colors.append(c[0], c[1], c[2], c[3] if len(c) > 3 else 255.0)

    def add_colors(self, colors: ArrayLike) -> None:
        """Appends many vertex colours. Equivalent to ofMesh::addColors.

        Args:
            colors: An (n, 3) or (n, 4) array, 0-255.
        """
        self.set_colors(np.concatenate((self.get_colors(), self._colors_from(colors))))

    def add_tex_coord(self, u: float, v: float) -> None:
        """Appends a texture coordinate. Equivalent to ofMesh::addTexCoord.

        Args:
            u: Horizontal, 0 at the left edge and 1 at the right.
            v: Vertical, 0 at the top edge and 1 at the bottom.
        """
        self._tex_coords.append(u, v)

    def add_tex_coords(self, uv: ArrayLike) -> None:
        """Appends many texture coordinates. Equivalent to ofMesh::addTexCoords.

        Args:
            uv: An (n, 2) array.
        """
        self.set_tex_coords(np.concatenate((self.get_tex_coords(), self._tex_from(uv))))

    def add_normal(self, x: float, y: float, z: float) -> None:
        """Appends a vertex normal. Equivalent to ofMesh::addNormal.

        Args:
            x: Normal x.
            y: Normal y.
            z: Normal z.
        """
        self._normals.append(x, y, z)

    def add_normals(self, normals: ArrayLike) -> None:
        """Appends many vertex normals. Equivalent to ofMesh::addNormals.

        Args:
            normals: An (n, 3) array.
        """
        self.set_normals(np.concatenate((self.get_normals(), self._normals_from(normals))))

    def add_index(self, i: int) -> None:
        """Appends a vertex index. Equivalent to ofMesh::addIndex.

        Args:
            i: The index of a vertex.
        """
        self._indices.append(i)

    def add_indices(self, indices: Iterable[int]) -> None:
        """Appends many vertex indices. Equivalent to ofMesh::addIndices.

        Args:
            indices: Vertex indices.

        Raises:
            TypeError: The indices are not integers.
        """
        self.set_indices(np.concatenate((self.get_indices(), self._indices_from(indices).ravel())))

    # --- numpy setters and getters ---------------------------------------------

    @staticmethod
    def _indices_from(indices) -> np.ndarray:
        a = np.asarray(indices)
        if a.size and a.dtype.kind not in "iu":
            raise TypeError(f"indices must be integers, not {a.dtype}")
        return a.astype(np.int64)

    @staticmethod
    def _vertices_from(xy) -> np.ndarray:
        a = _as_array("vertices", xy, (2, 3), np.float32)
        return a if a.shape[1] == 3 else np.pad(a, ((0, 0), (0, 1)))

    @staticmethod
    def _colors_from(colors) -> np.ndarray:
        a = _as_array("colors", colors, (3, 4), np.float32)
        return a if a.shape[1] == 4 else np.pad(a, ((0, 0), (0, 1)), constant_values=255.0)

    @staticmethod
    def _tex_from(uv) -> np.ndarray:
        return _as_array("tex_coords", uv, (2,), np.float32)

    @staticmethod
    def _normals_from(normals) -> np.ndarray:
        return _as_array("normals", normals, (3,), np.float32)

    @staticmethod
    def _attribute_from(name, data) -> np.ndarray:
        """Checks a named attribute and returns it as float32, int32 or uint32, (n,) or (n, k)."""
        if not isinstance(name, str) or not _GLSL_NAME.match(name):
            raise ValueError(
                f"attribute name {name!r} isn't a GLSL name (letters, digits and _, "
                "not starting with a digit)"
            )
        if name.startswith(("gl_", "kiln_")):
            raise ValueError(f"attribute name {name!r}: names starting gl_ or kiln_ are reserved")
        if name in _BUILT_IN_INPUTS:
            raise ValueError(f"{name} is a built-in vertex input: use {_BUILT_IN_INPUTS[name]}")
        a = np.asarray(data)
        if a.dtype.kind == "b":
            raise TypeError(f"attribute {name} is bool: give numbers (0 and 1)")
        if a.dtype.kind not in "fiu":
            raise TypeError(f"attribute {name} needs numbers, not {a.dtype}")
        if a.ndim not in (1, 2) or (a.ndim == 2 and not 1 <= a.shape[1] <= 4):
            raise ValueError(
                f"attribute {name} needs an (n,) or (n, k) array of 1 to 4 components, "
                f"got shape {a.shape}"
            )
        if a.dtype.kind == "f":
            return np.array(a, np.float32)
        target = np.int32 if a.dtype.kind == "i" else np.uint32
        info = np.iinfo(target)
        if a.size and (a.min() < info.min or a.max() > info.max):
            raise ValueError(
                f"attribute {name}'s values don't fit {info.dtype} ({a.min()}..{a.max()})"
            )
        return np.array(a, target)

    def set_vertices(self, xy: ArrayLike) -> None:
        """Replaces the vertices. Equivalent to ofMesh::addVertices after clearVertices.

        Args:
            xy: An (n, 2) or (n, 3) array of positions; z is stored, ignored in 2D.

        Raises:
            ValueError: The array has another shape.
        """
        self._vertices.set(self._vertices_from(xy))

    def set_colors(self, colors: ArrayLike) -> None:
        """Replaces the vertex colours. Equivalent to ofMesh::addColors after clearColors.

        Args:
            colors: An (n, 3) or (n, 4) array, 0-255 (alpha 255 when omitted).

        Raises:
            ValueError: The array has another shape.
        """
        self._colors.set(self._colors_from(colors))

    def set_tex_coords(self, uv: ArrayLike) -> None:
        """Replaces the texture coordinates. Equivalent to ofMesh::addTexCoords after a clear.

        Args:
            uv: An (n, 2) array of normalised uv.

        Raises:
            ValueError: The array has another shape.
        """
        self._tex_coords.set(self._tex_from(uv))

    def set_normals(self, normals: ArrayLike) -> None:
        """Replaces the vertex normals. Equivalent to ofMesh::addNormals after clearNormals.

        Raw shaders read them as ``in vec3 normal;``; Kiln's 2D drawing ignores them.

        Args:
            normals: An (n, 3) array, n the vertex count.

        Raises:
            ValueError: The array has another shape.
        """
        self._normals.set(self._normals_from(normals))

    def set_attribute(self, name: str, data: ArrayLike) -> None:
        """Gives each vertex a named value for raw shaders. Kiln-specific (oF has it on ofVbo).

        A raw shader (``Shader.load``) that declares ``in float age;`` reads
        the mesh's ``"age"``; Kiln's own drawing ignores attributes. Setting a
        name again replaces it.

        Args:
            name: The GLSL input's name: not ``position``, ``color``, ``normal``
                or ``texcoord`` (the built-in inputs), nor starting ``gl_`` or ``kiln_``.
            data: An (n,) array (one component: ``float``, ``int`` or ``uint``)
                or (n, k) with k from 1 to 4 (``vec2``..``vec4`` and their int
                forms), n the vertex count. Floats are stored as float32,
                signed integers as int32 and unsigned ones as uint32.

        Raises:
            ValueError: A bad name or shape, or integers out of 32-bit range.
            TypeError: The data isn't numbers (or is bool).
        """
        self._attributes[name] = self._attribute_from(name, data)

    def set_indices(self, indices: ArrayLike) -> None:
        """Replaces the indices. Equivalent to ofMesh::addIndices after clearIndices.

        Args:
            indices: An integer array of vertex indices, any shape (it is flattened).

        Raises:
            TypeError: The indices are not integers.
        """
        self._indices.set(self._indices_from(indices).reshape(-1, 1))

    def get_vertices(self) -> np.ndarray:
        """Returns the vertices. Equivalent to ofMesh::getVertices.

        Returns:
            An (n, 3) float32 array, the mesh's own data: edit it in place to
            move vertices.
        """
        return self._vertices.get()

    def get_colors(self) -> np.ndarray:
        """Returns the vertex colours. Equivalent to ofMesh::getColors.

        Returns:
            An (n, 4) float32 array, 0-255.
        """
        return self._colors.get()

    def get_tex_coords(self) -> np.ndarray:
        """Returns the texture coordinates. Equivalent to ofMesh::getTexCoords.

        Returns:
            An (n, 2) float32 array of normalised uv.
        """
        return self._tex_coords.get()

    def get_indices(self) -> np.ndarray:
        """Returns the indices. Equivalent to ofMesh::getIndices.

        Returns:
            A flat int64 array.
        """
        return self._indices.get().reshape(-1)

    def get_normals(self) -> np.ndarray:
        """Returns the vertex normals. Equivalent to ofMesh::getNormals.

        Returns:
            An (n, 3) float32 array, the mesh's own data.
        """
        return self._normals.get()

    def get_attribute(self, name: str) -> np.ndarray:
        """Returns a named attribute. Kiln-specific, no oF equivalent.

        Args:
            name: The attribute's name.

        Returns:
            The mesh's own (n,) or (n, k) array.

        Raises:
            KeyError: The mesh has no attribute of that name.
        """
        return self._attributes[name]

    def get_attribute_names(self) -> list[str]:
        """Returns the names of the mesh's attributes, in the order set. Kiln-specific."""
        return list(self._attributes)

    # --- Queries -----------------------------------------------------------------

    @property
    def vertex_count(self) -> int:
        """Returns how many vertices there are. Equivalent to ofMesh::getNumVertices."""
        return len(self._vertices)

    @property
    def index_count(self) -> int:
        """Returns how many indices there are. Equivalent to ofMesh::getNumIndices."""
        return len(self._indices)

    def has_colors(self) -> bool:
        """Returns whether the mesh has vertex colours. Equivalent to ofMesh::hasColors."""
        return len(self._colors) > 0

    def has_tex_coords(self) -> bool:
        """Returns whether the mesh has texture coordinates. Equivalent to ofMesh::hasTexCoords."""
        return len(self._tex_coords) > 0

    def has_indices(self) -> bool:
        """Returns whether the mesh has indices. Equivalent to ofMesh::hasIndices."""
        return len(self._indices) > 0

    def has_normals(self) -> bool:
        """Returns whether the mesh has normals. Equivalent to ofMesh::hasNormals."""
        return len(self._normals) > 0

    def has_attribute(self, name: str) -> bool:
        """Returns whether the mesh has a named attribute. Kiln-specific, no oF equivalent."""
        return name in self._attributes

    def clear(self) -> None:
        """Removes all vertex data, attributes and indices. Equivalent to ofMesh::clear."""
        for column in (
            self._vertices,
            self._colors,
            self._tex_coords,
            self._normals,
            self._indices,
        ):
            column.clear()
        self._attributes.clear()

    # --- Files -------------------------------------------------------------------

    def load(self, path: str | PathLike) -> bool:
        """Replaces the mesh with one read from an .obj or .ply file. Equivalent to ofMesh::load.

        Reads positions, normals, texture coordinates (flipped, so v = 0 is
        the top as in Kiln) and PLY vertex colours; polygons become triangle
        fans, and the mode TRIANGLES. A file without faces is a point cloud:
        its points, without indices, in mode POINTS. OBJ is read as ASCII; PLY as ascii or
        binary_little_endian. As ``Image.load``, a file that can't be read, or
        is malformed or cut short, leaves the mesh as it was and returns
        False, with a warning. Kiln
        draws in 2D, so a model's z is the shader's to use (see the Meshes
        tutorial).

        Args:
            path: The file to read.

        Returns:
            True if the file was read.
        """
        try:
            data = mesh_io.read(path)
        except (OSError, ValueError) as error:
            warnings.warn(
                f"Mesh.load(): couldn't read {path!s}: {error}", RuntimeWarning, stacklevel=2
            )
            return False
        self.clear()
        # Faceless files are point clouds; TRIANGLES would join unrelated points.
        self.mode = PrimitiveMode.TRIANGLES if "indices" in data else PrimitiveMode.POINTS
        self.set_vertices(data["vertices"])
        for key, setter in (
            ("colors", self.set_colors),
            ("tex_coords", self.set_tex_coords),
            ("normals", self.set_normals),
            ("indices", self.set_indices),
        ):
            if key in data:
                setter(data[key])
        return True

    # --- Drawing -----------------------------------------------------------------

    def draw(self) -> None:
        """Draws the mesh in its ``mode``. Equivalent to ofMesh::draw.

        Triangle modes are filled and, if a texture is bound, textured. The
        current transform, colour and blend mode apply (see the class
        docstring for how colours combine). Under a raw shader
        (``Shader.load``) the mesh is drawn as ``Vbo(mesh).draw()`` would draw
        it: by the program, with lines and points as the GPU draws them.

        Raises:
            ValueError: A colour or texture-coordinate count differs from the
                vertex count, or an index is out of range.
        """
        self._draw(wireframe=False)

    def draw_wireframe(self) -> None:
        """Strokes the edges of the mesh's triangles. Equivalent to ofMesh::drawWireframe.

        Each edge is drawn once, ``stroke(width=)`` points wide whatever the
        transform, in the ``tint`` colour (not the stroke colour). Line
        and point modes draw as ``draw`` does.

        Raises:
            ValueError: As for ``draw``.
        """
        self._draw(wireframe=True)

    def _order(self, n: int) -> np.ndarray:
        """Returns the vertex index sequence the mode reads (indices if any)."""
        if self.has_indices():
            seq = self.get_indices()
            if len(seq) and (seq.min() < 0 or seq.max() >= n):
                raise ValueError(
                    f"Mesh index out of range: indices span {seq.min()}..{seq.max()} "
                    f"but there are {n} vertices"
                )
            return seq
        return np.arange(n)

    def _tinted_colors(self, n: int, rgba) -> np.ndarray | None:
        """Returns the (n, 4) colours (0-1, times the current colour), or None without colours."""
        if not self.has_colors():
            return None
        colors = self.get_colors()
        if len(colors) != n:
            raise ValueError(f"Mesh has {len(colors)} colors for {n} vertices")
        return colors * (np.float32(1 / 255) * np.array(rgba, np.float32))

    def _draw(self, wireframe: bool) -> None:
        n = self.vertex_count
        if n == 0:
            return
        r = _state.renderer
        mode = self.mode
        seq = self._order(n)
        shader = r.current_shader
        if shader is not None and shader._raw:
            self._draw_raw(seq, wireframe)
            return
        colors = self._tinted_colors(n, r.style._tint_rgba)
        if mode in (
            PrimitiveMode.TRIANGLES,
            PrimitiveMode.TRIANGLE_STRIP,
            PrimitiveMode.TRIANGLE_FAN,
        ):
            tris = _triangles(seq, mode)
            if wireframe:
                self._draw_edges(r, _edges(tris), colors)
            elif len(tris):
                self._draw_triangles(r, tris, colors)
            return
        if mode == PrimitiveMode.POINTS:
            self._draw_points(r, seq, colors)
        elif mode == PrimitiveMode.LINES:
            k = len(seq) // 2 * 2
            self._draw_edges(r, np.stack((seq[0:k:2], seq[1:k:2]), 1), colors)
        else:
            loop = mode == PrimitiveMode.LINE_LOOP
            self._draw_path(r, seq, loop, colors)

    def _draw_raw(self, seq: np.ndarray, wireframe: bool) -> None:
        """Draws the mesh under a raw shader: through a Vbo of its data, made at this draw.

        A Mesh is uploaded at every draw anyway; the Vbo's buffers come from
        the pool and go back to it once the frame is rendered, so this builds
        no pipelines frame after frame. The wireframe is the triangles'
        edges as GPU lines.
        """
        from kiln.graphics.vbo import Vbo  # vbo imports mesh

        vbo = Vbo(self)
        vbo._noun = "Mesh"  # its raw-draw errors are about this Mesh
        if not wireframe or self.mode not in _TRIANGLE_MODES:
            vbo.draw()
            return
        vbo.upload_indices(_edges(_triangles(seq, self.mode)))
        vbo.draw(PrimitiveMode.LINES)

    def _draw_triangles(self, r, tris: np.ndarray, colors) -> None:
        tris = tris.ravel()
        n = self.vertex_count
        tex = r.bound_texture
        if tex is not None and (tex._slot is None or tex._renderer is not r):
            tex = None
        block = np.empty((len(tris), 8), np.float32)
        xy = self.get_vertices()
        m00, m01, m10, m11, tx, ty = r.matrix
        x, y = xy[tris, 0], xy[tris, 1]
        block[:, 0] = x * m00 + y * m01 + tx
        block[:, 1] = x * m10 + y * m11 + ty
        if tex is None:
            block[:, 2:4] = 0.0
            block[:, 5:7] = 1.0
        else:
            uv = self.get_tex_coords()
            if len(uv) == 0:
                block[:, 2:4] = 0.0
            elif len(uv) != n:
                raise ValueError(f"Mesh has {len(uv)} tex_coords for {n} vertices")
            else:
                # Through _uv: the pooled image's corner, flipped for an Fbo's texture.
                u0, v0, u1, v1 = tex._uv
                block[:, 2:4] = uv[tris] * np.array((u1 - u0, v1 - v0), np.float32) + np.array(
                    (u0, v0), np.float32
                )
            block[:, 5:7] = tex._uv_max
        # Flags (renderer.py, "Textured mesh batch"): the pixels are
        # premultiplied (1) and stored bottom row first (2), as an Fbo's are.
        slot = None if tex is None else tex._slot
        block[:, 7] = 0.0 if slot is None else slot.premultiplied + 2.0 * slot.bottom_up
        packed = block.view(np.uint32)
        if colors is None:
            packed[:, 4] = _pack(np.array(r.style._tint_rgba, np.float32)[None])[0]
        else:
            packed[:, 4] = _pack(colors)[tris]
        if r.open_batch != TMESH or r.open_texture is not tex:
            r.open_segment(TMESH, tex)
        r.push_mesh(block)

    def _draw_edges(self, r, edges: np.ndarray, colors) -> None:
        """Strokes (k, 2) vertex-index pairs as constant-width line records."""
        if len(edges) == 0:
            return
        xy = self.get_vertices()
        col = (
            np.array(r.style._tint_rgba, np.float32)[None]
            if colors is None
            else colors[edges[:, 0]]
        )
        block = _block(len(edges), KIND_LINE, r.style.stroke_width, col)
        block[:, 6:8] = xy[edges[:, 0], :2]
        block[:, 8:10] = xy[edges[:, 1], :2]
        r.append_records(block)

    def _draw_points(self, r, seq: np.ndarray, colors) -> None:
        xy = self.get_vertices()[seq, :2]
        col = np.array(r.style._tint_rgba, np.float32)[None] if colors is None else colors[seq]
        radius = 0.5 * r.style.stroke_width
        block = _block(len(seq), KIND_CIRCLE, STROKE_FILL, col)
        # Dots keep their size under any transform: only the centres are transformed.
        m00, m01, m10, m11, tx, ty = r.matrix
        block[:, 0:6] = IDENTITY
        block[:, 6] = xy[:, 0] * m00 + xy[:, 1] * m01 + tx
        block[:, 7] = xy[:, 0] * m10 + xy[:, 1] * m11 + ty
        block[:, 8] = radius
        r.append_records(block)

    def _draw_path(self, r, seq: np.ndarray, loop: bool, colors) -> None:
        if len(seq) < 2:
            return
        if colors is not None:  # per-segment colours: plain segments, no joins
            ends = np.roll(seq, -1) if loop else seq[1:]
            starts = seq if loop else seq[:-1]
            self._draw_edges(r, np.stack((starts, ends), 1), colors)
            return
        s = r.style
        m00, m01, m10, m11, tx, ty = r.matrix
        xy = self.get_vertices()[seq, :2].astype(np.float64)
        world = np.empty_like(xy)
        world[:, 0] = xy[:, 0] * m00 + xy[:, 1] * m01 + tx
        world[:, 1] = xy[:, 0] * m10 + xy[:, 1] * m11 + ty
        world = world[np.isfinite(world).all(axis=1)]
        block = tessellate.stroke([(world, loop)], s.stroke_width, r.fringe(), s._tint_rgba)
        if block is not None:
            if r.open_batch != MESH:
                r.open_segment(MESH)
            r.push_mesh(block)


def _pack(colors01: np.ndarray) -> np.ndarray:
    """Packs (n, 4) colours in 0-1 into n uint32s of four bytes (r, g, b, a), clamped."""
    return np.ascontiguousarray(np.rint(np.clip(colors01, 0.0, 1.0) * 255.0), np.uint8).view("<u4")[
        :, 0
    ]


_TRIANGLE_MODES = (
    PrimitiveMode.TRIANGLES,
    PrimitiveMode.TRIANGLE_STRIP,
    PrimitiveMode.TRIANGLE_FAN,
)


def _triangles(seq: np.ndarray, mode: PrimitiveMode) -> np.ndarray:
    """Returns the (t, 3) vertex indices of the triangles ``mode`` makes of ``seq``."""
    if mode == PrimitiveMode.TRIANGLES:
        return seq[: len(seq) // 3 * 3].reshape(-1, 3)
    t = len(seq) - 2
    if t <= 0:
        return np.empty((0, 3), seq.dtype)
    i = np.arange(t)
    if mode == PrimitiveMode.TRIANGLE_STRIP:
        return np.stack((seq[i], seq[i + 1], seq[i + 2]), 1)
    return np.stack((np.full(t, seq[0]), seq[i + 1], seq[i + 2]), 1)


def _edges(tris: np.ndarray) -> np.ndarray:
    """Returns the distinct (a, b) edges of (t, 3) triangles, each once."""
    if len(tris) == 0:
        return np.empty((0, 2), tris.dtype)
    pairs = np.concatenate((tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]))
    pairs.sort(axis=1)
    base = int(pairs.max()) + 1
    keys = np.unique(pairs[:, 0] * base + pairs[:, 1])
    return np.stack((keys // base, keys % base), 1)
