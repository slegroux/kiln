"""Vbo: geometry kept in OpenGL vertex buffer objects (VBOs), drawn without re-uploading."""

import operator
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike

from kiln import _state
from kiln._modes import Mode
from kiln.graphics.mesh import Mesh, PrimitiveMode, PrimitiveModeValue
from kiln.graphics.renderer import (
    _VBO_FORMAT,
    _VBO_STRIDE,
    RAW_ATTRIBUTES,
    RAW_FIRST_NAMED_LOCATION,
    RAW_INPUT_TYPES,
)


class BufferUsage(Mode):
    """How often a Vbo's data changes, a hint to the driver. Equivalent to GL_*_DRAW.

    The members stand for the OpenGL constants ofVbo takes (``GL_STATIC_DRAW``
    and friends); ``"dynamic"`` works as well as ``BufferUsage.DYNAMIC``. On
    Apple's drivers the hint changes nothing you can measure; it is kept so
    oF code ports unchanged.

    - ``STATIC``: set once, drawn many times (the default).
    - ``DYNAMIC``: changed now and then, drawn many times.
    - ``STREAM``: changed every frame.
    """

    __module__ = "kiln"  # documented and pickled as kiln.BufferUsage

    STATIC = "static"
    DYNAMIC = "dynamic"
    STREAM = "stream"


# The modes' values, for typing; tests/test_modes.py checks they match the enum.
BufferUsageValue = Literal["static", "dynamic", "stream"]


_ACCESS = {
    BufferUsage.STATIC: "static_draw",
    BufferUsage.DYNAMIC: "dynamic_draw",
    BufferUsage.STREAM: "stream_draw",
}
_UPDATE_METHODS = {
    "vertices": "write_vertices",
    "colors": "write_colors",
    "tex_coords": "write_tex_coords",
    "normals": "write_normals",
    "indices": "write_indices",
}
_ATTRIBUTES = tuple(_VBO_STRIDE)  # vertices, colors, tex_coords, normals, indices
_MAX_INDEX = 2**32 - 1
# A named attribute's buffer is "@" + its name (GLSL names have no "@").
_NAMED = "@"
_KIND_WORDS = {"f": "floats", "i": "signed integers", "u": "unsigned integers"}


def _integer(value, name: str) -> int:
    """Returns ``value`` as an int, or raises a TypeError naming the argument (float, bool, NaN)."""
    if isinstance(value, bool):
        raise TypeError(f"{name} must be an integer, got {value!r}")
    try:
        return operator.index(value)
    except TypeError:
        raise TypeError(f"{name} must be an integer, got {value!r}") from None


def _vertices(xy: ArrayLike) -> np.ndarray:
    return Mesh._vertices_from(xy)


def _colors(colors: ArrayLike) -> np.ndarray:
    return np.rint(np.clip(Mesh._colors_from(colors), 0.0, 255.0)).astype(np.uint8)


def _tex_coords(uv: ArrayLike) -> np.ndarray:
    return Mesh._tex_from(uv)


def _normals(normals: ArrayLike) -> np.ndarray:
    return Mesh._normals_from(normals)


def _named(name: str, data: ArrayLike, divisor=0) -> tuple[str, np.ndarray, str]:
    """Checks a named attribute: returns its buffer name, its array and its zengl format.

    A per-instance attribute's format ends ``" /i"`` (zengl's instance step).
    """
    divisor = _integer(divisor, "divisor")
    if divisor not in (0, 1):
        raise ValueError(
            f"divisor must be 0 (one value per vertex) or 1 (one per instance), got {divisor}"
        )
    array = Mesh._attribute_from(name, data)
    components = 1 if array.ndim == 1 else array.shape[1]
    return _NAMED + name, array, f"{components}{array.dtype.kind}" + (" /i" if divisor else "")


def _per_instance(layout: str) -> bool:
    return layout.endswith("/i")


def _indices(indices: ArrayLike) -> np.ndarray:
    a = Mesh._indices_from(indices).ravel()
    if a.size and (a.min() < 0 or a.max() > _MAX_INDEX):
        raise ValueError(f"Vbo indices must be 0..{_MAX_INDEX}, got {a.min()}..{a.max()}")
    return a.astype(np.uint32)


_CONVERT = {
    "vertices": _vertices,
    "colors": _colors,
    "tex_coords": _tex_coords,
    "normals": _normals,
    "indices": _indices,
}
_EMPTY = {
    "vertices": np.empty((0, 3), np.float32),
    "colors": np.empty((0, 4), np.uint8),
    "tex_coords": np.empty((0, 2), np.float32),
    "normals": np.empty((0, 3), np.float32),
    "indices": np.empty(0, np.uint32),
}


class Vbo:
    """Vertices, colours, texture coordinates and indices kept in GPU buffers. Equivalent to ofVbo.

    A Mesh is uploaded again every time it is drawn. A Vbo is uploaded once,
    when you give it data, and drawing it afterwards costs one draw call and
    no transfer, however many vertices it holds. Use it for geometry that
    stays put: terrain, a big parametric surface, a particle sprite sheet,
    a million-point cloud. Draw it as often as you like (100 times a frame is
    cheap), each time under a different transform or colour::

        vbo = kiln.Vbo(mesh)          # or Vbo(vertices=xy, colors=rgb, indices=tri)
        ...
        kiln.rotate(angle)            # radians
        vbo.draw()

    A Vbo draws exactly as the Mesh it came from would: positions in the
    current transform's local coordinates (z is stored and ignored in 2D),
    vertex colours times the current colour, a texture bound with
    ``with texture:`` sampled with the texture
    coordinates, any blend mode, inside an Fbo, and under a Shader material.
    The differences: lines are one pixel wide hairlines and points are
    squares ``stroke(width=)`` pixels across (a Mesh strokes real lines and
    round dots; the GPU draws only these), and triangles are not
    anti-aliased, as for Mesh. Vertex colours are stored as 8 bits per channel.

    A texture bound to a Vbo that has no ``tex_coords`` is sampled at its
    texel (0, 0) everywhere, exactly as for a Mesh without them. Keywords
    given with a ``mesh`` override that mesh's arrays: ``Vbo(mesh,
    vertices=xy)`` takes the mesh's colours, texture coordinates and indices
    and the new vertices; ``mode`` overrides the mesh's mode too.

    Change data with the ``upload_*`` methods (they replace an attribute,
    possibly with a different size) or, for a few vertices, the
    ``write_*`` methods, which upload only the range you give. Earlier
    draws of the frame always keep the data they were drawn with. Replacing
    a whole attribute costs only its upload, even after the Vbo was drawn in
    the same frame (in ``update`` or ``draw``): it goes into a fresh copy of
    the buffer. Two cases render the frame so far first instead: a rewrite
    once all 16 copies of an attribute were drawn in the frame, and new data
    that outgrows the Vbo's buffers. A *partial*
    update of a Vbo already drawn in the frame first renders the frame so
    far and then writes into a buffer the GPU may still be reading, which on
    macOS stalls the CPU for about 0.1 ms per update; do those at the top of
    the frame (in ``update``), or rewrite the whole attribute.

    Memory is pooled: a released or garbage-collected Vbo gives its GPU
    buffers (and the pipelines built for them) to the next Vbo of a similar
    size, so making and dropping Vbos every frame builds nothing new.

    For raw shaders (``Shader.load``) a Vbo also holds normals and *named
    attributes*, per-vertex values of your own (``attributes={"age": ages}``
    or ``upload_attribute("age", ages)``), which reach the vertex inputs of the
    same name: ``in vec3 normal;``, ``in float age;``. Kiln's own drawing
    ignores them, and z.

    **Instancing.** Per-instance attributes (``instance_attributes={"center":
    xy}``, or ``divisor=1``) hold one value per *instance*: ``draw()`` under a
    raw shader then draws the whole Vbo once per row of them, in one draw
    call, and the vertex shader places each copy with its values (and
    ``gl_InstanceID``)::

        swarm = kiln.Vbo(fish_mesh, instance_attributes={"center": xy, "tint": rgba})
        with shader:
            swarm.draw()                   # len(xy) fish; or draw(instances=n)

    Rewriting per-instance data every frame is cheap, even after a draw in
    the same frame: a whole rewrite (``upload_attribute``, or a
    ``write_attribute`` of all of it) goes into another copy of the
    buffer while the earlier draw keeps reading its own, so nothing waits
    for the GPU (within the two limits above).

    Args:
        mesh: Optional Mesh to copy (see ``upload_mesh``); its mode becomes the
            Vbo's.
        vertices: Optional (n, 2) or (n, 3) array of positions.
        colors: Optional (n, 3) or (n, 4) array, 0-255.
        tex_coords: Optional (n, 2) array of normalised uv.
        indices: Optional integer array of vertex indices, any shape.
        mode: How the vertices form shapes; the mesh's or ``TRIANGLES`` if omitted.
        usage: A ``BufferUsage`` hint.
        normals: Optional (n, 3) array of normals.
        attributes: Optional named per-vertex attributes, ``{name: array}``
            (see ``upload_attribute``).
        instance_attributes: Optional named per-instance attributes, ``{name:
            array}``, one row per instance (``upload_attribute(..., divisor=1)``).

    Attributes:
        mode: The default PrimitiveMode of ``draw``.
        usage: The BufferUsage hint.
        uploads: How many GPU buffer writes this Vbo has made. Drawing never
            adds to it; tests and profiles can watch it.
        uploaded_bytes: How many bytes those writes moved.
    """

    def __init__(
        self,
        mesh: Mesh | None = None,
        vertices: ArrayLike | None = None,
        colors: ArrayLike | None = None,
        tex_coords: ArrayLike | None = None,
        indices: ArrayLike | None = None,
        mode: PrimitiveMode | PrimitiveModeValue | None = None,
        usage: BufferUsage | BufferUsageValue = BufferUsage.STATIC,
        normals: ArrayLike | None = None,
        attributes: dict | None = None,
        instance_attributes: dict | None = None,
    ) -> None:
        self._mode = PrimitiveMode.TRIANGLES
        self.usage = BufferUsage(usage)
        self.uploads = 0
        self.uploaded_bytes = 0
        self._storage = None  # a renderer.VboStorage, or None until data arrives
        self._renderer = None
        # Element counts by buffer name, the built-in ones and "@" + each named attribute's.
        self._counts = dict.fromkeys(_ATTRIBUTES, 0)
        self._formats = {}  # "@" + name -> zengl format, for the named attributes
        self._checked = None  # the (program, layout) a raw draw last checked
        self._noun = "Vbo"  # how raw-draw errors name it: a Mesh drawn raw sets "Mesh"
        # An upper bound on the largest index; exact unless an update replaced some.
        self._index_max = -1
        self._index_max_exact = True
        arrays = {}
        if mesh is not None:
            arrays.update(self._mesh_arrays(mesh))  # its named attributes' formats too
            self.mode = mesh.mode
        given = {
            "vertices": vertices,
            "colors": colors,
            "tex_coords": tex_coords,
            "normals": normals,
            "indices": indices,
        }
        arrays.update({k: _CONVERT[k](v) for k, v in given.items() if v is not None})
        for divisor, named in enumerate((attributes, instance_attributes)):
            for name, data in (named or {}).items():
                key, array, layout = _named(name, data, divisor)
                arrays[key] = array
                self._formats[key] = layout
        if mode is not None:
            self.mode = PrimitiveMode(mode)
        if arrays:
            self._fill(arrays, replace_all=mesh is not None)

    @property
    def mode(self) -> PrimitiveMode:
        """The default PrimitiveMode of ``draw``; setting an invalid one raises ValueError."""
        return self._mode

    @mode.setter
    def mode(self, mode: PrimitiveMode | PrimitiveModeValue) -> None:
        self._mode = PrimitiveMode(mode)

    # --- Setting data -----------------------------------------------------------------

    def _mesh_arrays(self, mesh: Mesh) -> dict:
        """A Mesh's arrays by buffer name, its named attributes' formats into ``_formats``."""
        arrays = {"vertices": _vertices(mesh.get_vertices())}
        arrays["colors"] = _colors(mesh.get_colors()) if mesh.has_colors() else _EMPTY["colors"]
        arrays["tex_coords"] = (
            _tex_coords(mesh.get_tex_coords()) if mesh.has_tex_coords() else _EMPTY["tex_coords"]
        )
        arrays["normals"] = mesh.get_normals() if mesh.has_normals() else _EMPTY["normals"]
        arrays["indices"] = (
            _indices(mesh.get_indices()) if mesh.has_indices() else _EMPTY["indices"]
        )
        self._formats = {}
        for name in mesh.get_attribute_names():
            key, array, layout = _named(name, mesh.get_attribute(name))
            arrays[key] = array
            self._formats[key] = layout
        return arrays

    def upload_mesh(self, mesh: Mesh, usage: BufferUsage | BufferUsageValue | None = None) -> None:
        """Replaces everything with a Mesh's data and mode. Equivalent to ofVbo::setMesh.

        Args:
            mesh: The Mesh to copy: its vertices, colours (if it has any),
                texture coordinates, normals, named attributes, indices and mode.
            usage: A ``BufferUsage`` hint; the current one if omitted.

        Raises:
            ValueError: The mesh's data has an unsupported shape.
            RuntimeError: No App is running.
        """
        formats = self._formats
        try:
            arrays = self._mesh_arrays(mesh)
            self._set_usage(usage)
            self.mode = mesh.mode
            self._fill(arrays, replace_all=True)
        except BaseException:
            self._formats = formats  # _mesh_arrays replaced them
            raise

    def upload_vertices(
        self, vertices: ArrayLike, usage: BufferUsage | BufferUsageValue | None = None
    ) -> None:
        """Replaces the vertex positions. Equivalent to ofVbo::setVertexData.

        Args:
            vertices: An (n, 2) or (n, 3) array; z is stored, ignored in 2D.
            usage: A ``BufferUsage`` hint; the current one if omitted.

        Raises:
            ValueError: The array has another shape.
            RuntimeError: No App is running.
        """
        self._set("vertices", vertices, usage)

    def upload_colors(
        self, colors: ArrayLike, usage: BufferUsage | BufferUsageValue | None = None
    ) -> None:
        """Replaces the vertex colours. Equivalent to ofVbo::setColorData.

        Args:
            colors: An (n, 3) or (n, 4) array, 0-255 (alpha 255 when omitted), n
                the vertex count.
            usage: A ``BufferUsage`` hint; the current one if omitted.

        Raises:
            ValueError: The array has another shape.
            RuntimeError: No App is running.
        """
        self._set("colors", colors, usage)

    def upload_tex_coords(
        self, tex_coords: ArrayLike, usage: BufferUsage | BufferUsageValue | None = None
    ) -> None:
        """Replaces the texture coordinates. Equivalent to ofVbo::setTexCoordData.

        Args:
            tex_coords: An (n, 2) array of normalised uv (0, 0 top-left), n the vertex count.
            usage: A ``BufferUsage`` hint; the current one if omitted.

        Raises:
            ValueError: The array has another shape.
            RuntimeError: No App is running.
        """
        self._set("tex_coords", tex_coords, usage)

    def upload_normals(
        self, normals: ArrayLike, usage: BufferUsage | BufferUsageValue | None = None
    ) -> None:
        """Replaces the normals. Equivalent to ofVbo::setNormalData.

        A raw shader reads them as ``in vec3 normal;``; Kiln's 2D drawing ignores them.

        Args:
            normals: An (n, 3) array, n the vertex count.
            usage: A ``BufferUsage`` hint; the current one if omitted.

        Raises:
            ValueError: The array has another shape.
            RuntimeError: No App is running.
        """
        self._set("normals", normals, usage)

    def upload_attribute(
        self,
        name: str,
        data: ArrayLike,
        divisor: int = 0,
        usage: BufferUsage | BufferUsageValue | None = None,
    ) -> None:
        """Gives each vertex, or each instance, a named value for raw shaders.

        Equivalent to ofVbo::setAttributeData and ofVbo::setAttributeDivisor.
        A raw shader (``Shader.load``) that declares ``in float age;`` reads
        the Vbo's ``"age"``. oF binds attributes by location; Kiln binds them
        by name, and gives each named input a location from 4 up. Setting a
        name again replaces it (with another size or type if you like); a
        rewrite of the same size is cheap even after a draw in the same frame
        (see the class docstring).

        Args:
            name: The GLSL input's name (not ``position``, ``color``,
                ``normal`` or ``texcoord``, which are the built-in data).
            data: An (n,) or (n, k) array, k from 1 to 4: floats for
                ``float``/``vecK`` inputs, integers for ``int``/``ivecK``
                (signed) or ``uint``/``uvecK`` (unsigned). n is the vertex
                count, or the instance count with ``divisor=1``.
            divisor: 0 for one value per vertex, 1 for one per instance
                (``draw(instances=...)``); oF's other divisors aren't supported.
            usage: A ``BufferUsage`` hint; the current one if omitted.

        Raises:
            ValueError: A bad name, shape or divisor, or integers out of 32-bit range.
            TypeError: The data isn't numbers.
            RuntimeError: No App is running.
        """
        key, array, layout = _named(name, data, divisor)
        self._set_usage(usage)
        formats = dict(self._formats)
        self._formats[key] = layout
        try:
            self._fill({key: array})
        except RuntimeError:
            self._formats = formats
            raise

    def write_attribute(self, name: str, data: ArrayLike, offset: int = 0) -> None:
        """Overwrites some values of a named attribute. Equivalent to ofVbo::updateAttributeData.

        Args:
            name: The attribute's name.
            data: An (m,) or (m, k) array of the attribute's type and components.
            offset: The index of the first value to overwrite.

        Raises:
            ValueError: The Vbo has no such attribute, the range is outside
                it, or the data's components or type differ.
            RuntimeError: No App is running.
        """
        have = self._formats.get(_NAMED + name, "")
        key, array, layout = _named(name, data, int(_per_instance(have)))
        if have and layout != have:
            raise ValueError(
                f"Vbo.write_attribute(): {name} holds {have.split()[0]} values, not "
                f"{layout.split()[0]}; use upload_attribute to change its type"
            )
        self._update(key, array, offset, f"write_attribute({name!r})")

    def upload_indices(
        self, indices: ArrayLike, usage: BufferUsage | BufferUsageValue | None = None
    ) -> None:
        """Replaces the indices. Equivalent to ofVbo::setIndexData.

        Args:
            indices: An integer array of vertex indices, any shape (it is flattened).
            usage: A ``BufferUsage`` hint; the current one if omitted.

        Raises:
            TypeError: The indices are not integers.
            ValueError: An index is negative.
            RuntimeError: No App is running.
        """
        self._set("indices", indices, usage)

    def _set(self, attribute: str, data: ArrayLike, usage) -> None:
        array = _CONVERT[attribute](data)  # validated before anything changes
        self._set_usage(usage)
        self._fill({attribute: array})

    def _set_usage(self, usage) -> None:
        if usage is not None:
            self.usage = BufferUsage(usage)

    def _live(self, call: str):
        """Returns the running renderer, or raises if there is none or this Vbo's window closed."""
        r = _state.renderer
        r.vbos  # noqa: B018 (raises the "need a running App" RuntimeError)
        if self._storage is not None and self._renderer is not r:
            raise RuntimeError(
                f"Vbo.{call}(): this Vbo belongs to a window that has closed; create Vbos in "
                "App.setup"
            )
        return r

    def _fill(self, arrays: dict, replace_all: bool = False) -> None:
        """Gives the Vbo ``arrays`` (buffer name -> converted array), replacing those buffers.

        ``_formats`` already has the named attributes' formats; ``replace_all``
        drops every buffer not in ``arrays`` (``upload_mesh``).
        """
        r = self._live("upload_*")
        counts = dict.fromkeys(_ATTRIBUTES, 0) if replace_all else dict(self._counts)
        counts.update({k: len(a) for k, a in arrays.items()})
        keep = () if replace_all else tuple(k for k in counts if k not in arrays)
        key = self._pool_key(r, counts)
        if self._storage is not None and _fits(self._storage.key, key):
            # Same buffers: each whole rewrite goes to a generation no draw of this
            # frame reads, so earlier draws keep the old data without a render.
            for attribute, array in arrays.items():
                if len(array):
                    self._rewrite(r, attribute, array)
        else:
            r.flush_if_used(self)  # earlier draws keep the old data
            self._resize(r, key, keep)
            for attribute, array in arrays.items():
                if len(array):
                    self._write(attribute, array, 0)
        self._counts = counts
        self._checked = None
        if "indices" in arrays:
            self._index_max = int(arrays["indices"].max()) if len(arrays["indices"]) else -1
            self._index_max_exact = True

    def _pool_key(self, r, counts: dict) -> tuple:
        """The VboPool key for buffers holding ``counts`` elements (by buffer name)."""
        layouts = {
            k: _VBO_FORMAT.get(k) or self._formats[k]
            for k, n in counts.items()
            if n and k not in ("vertices", "indices")
        }
        per_instance = {k for k, f in layouts.items() if _per_instance(f)}
        return r.vbos.key_for(
            max(n for k, n in counts.items() if k != "indices" and k not in per_instance),
            counts["indices"],
            max((counts[k] for k in per_instance), default=0),
            layouts,
            _ACCESS[self.usage],
        )

    def _resize(self, r, key: tuple, keep: tuple) -> None:
        """Moves the Vbo to a storage of pool key ``key``, copying the ``keep`` buffers."""
        pool = r.vbos
        old = self._storage
        new = pool.acquire(key)
        self._storage = new
        self._renderer = r
        if old is not None:
            for attribute in keep:
                n = self._counts[attribute]
                if n and attribute in new.buffers:
                    stride = self._stride(attribute)
                    data = old.buffers[attribute].read(size=n * stride)
                    new.buffers[attribute].write(data)
                    self.uploads += 1
                    self.uploaded_bytes += n * stride
            pool.release(old)

    def _stride(self, attribute: str) -> int:
        """The bytes per element of a buffer."""
        stride = _VBO_STRIDE.get(attribute)
        return stride if stride is not None else 4 * int(self._formats[attribute][0])

    def _write(self, attribute: str, array: np.ndarray, offset: int, buffer=None) -> None:
        array = np.ascontiguousarray(array)
        buffer = self._storage.buffers[attribute] if buffer is None else buffer
        buffer.write(array, offset=offset * self._stride(attribute))
        self.uploads += 1
        self.uploaded_bytes += array.nbytes

    def _rewrite(self, r, attribute: str, array: np.ndarray) -> None:
        """Replaces a whole buffer's data, in a generation no draw of this frame reads."""
        buffer = r.vbos.rewrite_target(self._storage, attribute, r.frame_serial)
        if buffer is None:  # rewritten too often this frame: render the frame so far first
            r.flush_if_used(self)
        self._write(attribute, array, 0, buffer)

    # --- Partial updates --------------------------------------------------------------

    def write_vertices(self, vertices: ArrayLike, offset: int = 0) -> None:
        """Overwrites some vertex positions in place. Equivalent to ofVbo::updateVertexData.

        Only the bytes of ``vertices`` are uploaded. See the class docstring for
        the cost of updating a Vbo that was drawn earlier in the same frame.

        Args:
            vertices: An (m, 2) or (m, 3) array.
            offset: The index of the first vertex to overwrite.

        Raises:
            ValueError: The range ``offset`` to ``offset + m`` is outside the
                vertices, or the array has another shape.
            RuntimeError: No App is running.
        """
        self._update("vertices", vertices, offset)

    def write_colors(self, colors: ArrayLike, offset: int = 0) -> None:
        """Overwrites some vertex colours in place. Equivalent to ofVbo::updateColorData.

        Args:
            colors: An (m, 3) or (m, 4) array, 0-255.
            offset: The index of the first vertex to overwrite.

        Raises:
            ValueError: The Vbo has no colours, or the range is outside them.
            RuntimeError: No App is running.
        """
        self._update("colors", colors, offset)

    def write_tex_coords(self, tex_coords: ArrayLike, offset: int = 0) -> None:
        """Overwrites some texture coordinates in place. Equivalent to ofVbo::updateTexCoordData.

        Args:
            tex_coords: An (m, 2) array.
            offset: The index of the first vertex to overwrite.

        Raises:
            ValueError: The Vbo has no tex_coords, or the range is outside them.
            RuntimeError: No App is running.
        """
        self._update("tex_coords", tex_coords, offset)

    def write_normals(self, normals: ArrayLike, offset: int = 0) -> None:
        """Overwrites some normals in place. Equivalent to ofVbo::updateNormalData.

        Args:
            normals: An (m, 3) array.
            offset: The index of the first vertex to overwrite.

        Raises:
            ValueError: The Vbo has no normals, or the range is outside them.
            RuntimeError: No App is running.
        """
        self._update("normals", normals, offset)

    def write_indices(self, indices: ArrayLike, offset: int = 0) -> None:
        """Overwrites some indices in place. Equivalent to ofVbo::updateIndexData.

        Args:
            indices: An integer array (flattened).
            offset: The position of the first index to overwrite.

        Raises:
            ValueError: The Vbo has no indices, or the range is outside them.
            TypeError: The indices are not integers.
            RuntimeError: No App is running.
        """
        self._update("indices", indices, offset)

    def _update(self, attribute: str, data: ArrayLike, offset: int, call: str = "") -> None:
        array = _CONVERT[attribute](data) if attribute in _CONVERT else data
        r = self._live(call or _UPDATE_METHODS[attribute])
        n = self._counts.get(attribute, 0)
        if n == 0:
            what = attribute.removeprefix(_NAMED)
            raise ValueError(
                f"Vbo has no {what} to update: give it some with the set_* methods first"
            )
        offset = _integer(offset, "offset")
        if offset < 0 or offset + len(array) > n:
            raise ValueError(
                f"the update range [{offset}, {offset + len(array)}) is outside the Vbo's "
                f"{n} {attribute.removeprefix(_NAMED)}"
            )
        if len(array) == 0:
            return
        if offset == 0 and len(array) == n:
            self._rewrite(r, attribute, array)  # all of it: no render needed
        else:
            r.flush_if_used(self)  # earlier draws keep the old data
            self._write(attribute, array, offset)
        if attribute == "indices":
            self._index_max = max(self._index_max, int(array.max()))
            self._index_max_exact = False

    # --- Queries ------------------------------------------------------------------------

    @property
    def vertex_count(self) -> int:
        """Returns how many vertices there are. Equivalent to ofVbo::getNumVertices."""
        return self._counts["vertices"]

    @property
    def index_count(self) -> int:
        """Returns how many indices there are. Equivalent to ofVbo::getNumIndices."""
        return self._counts["indices"]

    def has_colors(self) -> bool:
        """Returns whether the Vbo has vertex colours. Equivalent to ofVbo::getUsingColors."""
        return self._counts["colors"] > 0

    def has_tex_coords(self) -> bool:
        """Returns whether it has texture coordinates. Equivalent to ofVbo::getUsingTexCoords."""
        return self._counts["tex_coords"] > 0

    def has_indices(self) -> bool:
        """Returns whether the Vbo has indices. Equivalent to ofVbo::getUsingIndices."""
        return self._counts["indices"] > 0

    def has_normals(self) -> bool:
        """Returns whether the Vbo has normals. Equivalent to ofVbo::getUsingNormals."""
        return self._counts["normals"] > 0

    def has_attribute(self, name: str) -> bool:
        """Returns whether the Vbo has a named attribute. Equivalent to ofVbo::hasAttribute."""
        return self._counts.get(_NAMED + name, 0) > 0

    def get_attribute_names(self) -> list[str]:
        """Returns the names of the Vbo's named attributes, in the order set. Kiln-specific."""
        return [k[1:] for k in self._formats if self._counts.get(k)]

    @property
    def instance_count(self) -> int:
        """Returns how many instances a draw can have. Kiln-specific, no oF equivalent.

        Returns:
            The smallest per-instance attribute's count, or 0 without any.
        """
        counts = [self._counts[k] for k, f in self._formats.items() if _per_instance(f)]
        return min(counts, default=0)

    # --- Drawing ------------------------------------------------------------------------

    def draw(
        self,
        mode: PrimitiveMode | PrimitiveModeValue | None = None,
        first: int = 0,
        count: int | None = None,
        instances: int | None = None,
    ) -> None:
        """Draws the Vbo, or a range of it. Equivalent to ofVbo::draw.

        With indices the range counts indices, otherwise vertices (oF's
        ``draw`` always reads vertices; its ``drawElements`` reads indices, as
        ``draw_elements`` does here). The current transform, colour, blend
        mode, target, bound texture and shader apply, as for ``Mesh.draw``.
        Under a raw shader (``Shader.load``) the program draws it, reading
        the Vbo's data through its attributes (see ``Shader``), once per
        instance when it has per-instance attributes.

        Args:
            mode: How to read the vertices; the Vbo's own ``mode`` if omitted.
            first: The first vertex (or index) to draw.
            count: How many; all from ``first`` on if omitted.
            instances: How many copies a raw shader draws, in one draw call
                (``draw_instanced``); if omitted, as many as the per-instance
                attributes have, or one without them. 0 draws nothing.

        Raises:
            ValueError: The range is outside the data, a colour or texture
                coordinate count differs from the vertex count, an index
                is out of range, or a per-instance attribute has fewer rows
                than ``instances`` (or, without it, they differ).
            TypeError: ``instances`` is not an integer.
            RuntimeError: No App is running, the Vbo's window has closed, or
                ``instances`` is given without a raw shader.
        """
        self._draw("draw", mode, self._counts["indices"] > 0, first, count, instances)

    def draw_elements(
        self,
        mode: PrimitiveMode | PrimitiveModeValue | None = None,
        count: int | None = None,
        offset: int = 0,
        instances: int | None = None,
    ) -> None:
        """Draws a range of the indices. Equivalent to ofVbo::drawElements.

        Args:
            mode: How to read the vertices; the Vbo's own ``mode`` if omitted.
            count: How many indices; all from ``offset`` on if omitted.
            offset: The first index to draw.
            instances: How many instances, as for ``draw``.

        Raises:
            ValueError: The Vbo has no indices, or as for ``draw``.
            TypeError: As for ``draw``.
            RuntimeError: No App is running, or as for ``draw``.
        """
        if not self.has_indices():
            raise ValueError("Vbo.draw_elements(): the Vbo has no indices; use draw()")
        self._draw("draw_elements", mode, True, offset, count, instances)

    def draw_instanced(
        self,
        mode: PrimitiveMode | PrimitiveModeValue | None,
        first: int,
        count: int,
        instances: int,
    ):
        """Draws a range ``instances`` times, in one call. Equivalent to ofVbo::drawInstanced.

        The same as ``draw(mode, first, count, instances=instances)``: needs a
        raw shader, which tells the copies apart by ``gl_InstanceID`` or by
        per-instance attributes.

        Args:
            mode: How to read the vertices; the Vbo's own ``mode`` if None.
            first: The first vertex (or index, with indices) to draw.
            count: How many.
            instances: How many instances.
        """
        self._draw("draw_instanced", mode, self._counts["indices"] > 0, first, count, instances)

    def draw_elements_instanced(
        self, mode: PrimitiveMode | PrimitiveModeValue | None, count: int, instances: int
    ):
        """Draws ``count`` indices ``instances`` times. Equivalent to ofVbo::drawElementsInstanced.

        Args:
            mode: How to read the vertices; the Vbo's own ``mode`` if None.
            count: How many indices, from the first.
            instances: How many instances.
        """
        if not self.has_indices():
            raise ValueError("Vbo.draw_elements_instanced(): the Vbo has no indices")
        self._draw("draw_elements_instanced", mode, True, 0, count, instances)

    def _instances(self, call: str, instances, raw: bool) -> int:
        """The draw's instance count, checked against the per-instance attributes."""
        if instances is not None:
            instances = _integer(instances, "instances")
            if instances < 0:
                raise ValueError(f"Vbo.{call}(): instances must be 0 or more, got {instances}")
            if not raw:
                raise RuntimeError(
                    f"Vbo.{call}(): instances need a raw shader (Shader.load) that places each "
                    "copy, with gl_InstanceID or per-instance attributes; Kiln's own drawing "
                    "draws one"
                )
        if not raw:
            return 1
        rows = {k[1:]: self._counts[k] for k, f in self._formats.items() if _per_instance(f)}
        if instances is None:
            if len(set(rows.values())) > 1:
                listed = ", ".join(f"{name} {n}" for name, n in rows.items())
                raise ValueError(
                    f"Vbo.{call}(): the per-instance attributes differ: {listed}; pass "
                    "instances= to say how many to draw"
                )
            return next(iter(rows.values()), 1)
        for name, n in rows.items():
            if instances > n:
                raise ValueError(
                    f"Vbo.{call}(): the draw asks for {instances} instances but its {name} has {n}"
                )
        return instances

    def _draw(self, call: str, mode, indexed: bool, first: int, count, instances=None) -> None:
        r = self._live(call)
        mode = self._mode if mode is None else PrimitiveMode(mode)
        first = _integer(first, "first" if call == "draw" else "offset")
        if count is not None:
            count = _integer(count, "count")
        counts = self._counts
        n = counts["vertices"]
        total = counts["indices"] if indexed else n
        if count is None:
            count = total - first
        if first < 0 or count < 0 or first + count > total:
            what = "indices" if indexed else "vertices"
            raise ValueError(
                f"Vbo.{call}(): the range [{first}, {first + count}) is outside the {total} {what}"
            )
        if count == 0:
            return
        if counts["colors"] and counts["colors"] != n:
            raise ValueError(f"Vbo has {counts['colors']} colors for {n} vertices")
        if counts["normals"] and counts["normals"] != n:
            raise ValueError(f"Vbo has {counts['normals']} normals for {n} vertices")
        for key, layout in self._formats.items():
            if counts[key] != n and not _per_instance(layout):
                what = f"{counts[key]} {key[1:]} values for {n} vertices"
                raise ValueError(f"{self._noun} has {what}")
        shader = r.current_shader
        raw = shader is not None and shader._raw
        instances = self._instances(call, instances, raw)
        if instances == 0:
            return
        if raw and self._checked != (shader._program, self._formats):
            self._check_raw(r, shader)
        tex = r.bound_texture
        if tex is not None and (tex._slot is None or tex._renderer is not r):
            tex = None
        if tex is not None and counts["tex_coords"] not in (0, n):
            raise ValueError(f"Vbo has {counts['tex_coords']} tex_coords for {n} vertices")
        if indexed and self._index_max >= n:
            self._check_indices(r, n)
        r.push_vbo(self, tex, mode.value, indexed, first, count, instances)

    def _check_raw(self, r, shader) -> None:
        """Checks a raw program's named inputs against the Vbo's attributes (once per layout).

        Raises:
            ValueError: The program reads a named attribute the Vbo lacks, or
                one of other components or another number type.
        """
        program = shader._program
        types = program.attribute_types
        for name, location in program.active_attributes.items():
            if location < RAW_FIRST_NAMED_LOCATION:
                continue
            gltype, layout = types[name], self._formats.get(_NAMED + name)
            noun = self._noun
            if layout is None:
                built_in = ", ".join(RAW_ATTRIBUTES)
                raise ValueError(
                    f"the raw shader reads `in {gltype} {name};` but the {noun} has no {name}: "
                    f"give it one with upload_attribute({name!r}, values) (Kiln's own inputs are "
                    f"{built_in})"
                )
            kind, components = RAW_INPUT_TYPES[gltype]
            if layout[1] != kind:
                raise ValueError(
                    f"`in {gltype} {name};` needs {_KIND_WORDS[kind]}, but the {noun}'s {name} "
                    f"holds {_KIND_WORDS[layout[1]]} (as float32, int32 or uint32 arrays)"
                )
            if int(layout[0]) != components:
                raise ValueError(
                    f"`in {gltype} {name};` is a {gltype}, but the {noun}'s {name} has "
                    f"{layout[0]} components"
                )
        for key in self._formats:
            name = key[1:]
            if name not in program.active_attributes and ("attribute", name) not in shader._warned:
                shader._warned.add(("attribute", name))
                r._warn_at_draw(
                    f"The raw shader doesn't read the attribute {name!r} of this {self._noun}: "
                    f"it declares no `in ... {name};` that it uses, so the values are ignored. "
                    "(Warned once.)"
                )
        self._checked = (program, dict(self._formats))

    def _check_indices(self, r, n: int) -> None:
        """Raises if an index is out of range, finding the true maximum after updates."""
        if not self._index_max_exact:
            data = self._storage.buffers["indices"].read(size=self._counts["indices"] * 4)
            self._index_max = int(np.frombuffer(data, np.uint32).max())
            self._index_max_exact = True
        if self._index_max >= n:
            raise ValueError(
                f"Vbo index out of range: the largest index is {self._index_max} "
                f"but there are {n} vertices"
            )

    # --- Lifetime -----------------------------------------------------------------------

    def release(self) -> None:
        """Frees the GPU buffers and empties the Vbo. Equivalent to ofVbo::clear.

        Draws made earlier in the frame are kept. The buffers go back to a
        pool, with their pipelines, for the next Vbo of a similar size, so
        making and releasing Vbos often is cheap. Vbos are also released when
        garbage collected, and with their window. The Vbo can be filled again
        afterwards.
        """
        storage = self._storage
        if storage is not None:
            r = self._renderer
            if r is _state.renderer:  # otherwise the window closed and took the buffers with it
                r.flush_if_used(self)
                r.vbos.release(storage)
        self._storage = self._renderer = None
        self._counts = dict.fromkeys(_ATTRIBUTES, 0)
        self._formats = {}
        self._checked = None
        self._index_max, self._index_max_exact = -1, True

    def __del__(self) -> None:
        try:
            storage = self._storage
            if storage is not None and self._renderer is _state.renderer:
                # No GL calls in a finaliser: the pool takes the buffers back at the
                # next frame start (a collected Vbo has no pending draws).
                self._renderer.vbos.release_later(storage)
        except Exception:  # never raise from a finaliser (at exit, say)
            pass


def _fits(have: tuple, want: tuple) -> bool:
    """Whether a storage with key ``have`` can hold what ``want`` asks, without wasting over 2x.

    Keys are ``(vertex, index, instance capacity, buffers, access)``.
    """
    if have[3:] != want[3:]:
        return False
    return all(w <= h <= 2 * w for h, w in zip(have[:3], want[:3], strict=True))
