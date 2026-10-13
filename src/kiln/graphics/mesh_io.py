"""Small numpy readers for .obj and .ply meshes (Mesh.load).

``read(path)`` returns a dict of numpy arrays: ``vertices`` (n, 3), and when
the file has them ``normals`` (n, 3), ``tex_coords`` (n, 2, v = 0 at the top as
Kiln's texture coordinates are, so the file's v is flipped), ``colors`` (n, 4,
0-255) and ``indices`` (polygons split into triangle fans).

- OBJ: ASCII ``v``, ``vt``, ``vn`` and ``f`` lines (``v``, ``v/vt``,
  ``v//vn``, ``v/vt/vn``, negative indices) and ``#`` comments. Each
  distinct corner becomes one vertex, since OBJ indexes positions, uv and
  normals separately. Corners without uv or a normal get zeros (uv (0, 0),
  not flipped) when others have them. A file without ``f`` lines is a point
  cloud: its ``v`` rows, without indices. Other lines (groups, materials,
  smoothing) are ignored.
- PLY: ``ascii`` and ``binary_little_endian``; the vertex element's x y z, nx
  ny nz, red green blue alpha, and s t (or u v, texture_u texture_v), and the
  face element's vertex_indices list. Other elements are skipped. Integer
  colours are 0-255, float ones (float or double) 0-1.

Any malformed file raises ValueError (``Mesh.load`` turns it into a warning).
"""

from pathlib import Path

import numpy as np

_PLY_TYPES = {
    **dict.fromkeys(("char", "int8"), "i1"),
    **dict.fromkeys(("uchar", "uint8"), "u1"),
    **dict.fromkeys(("short", "int16"), "i2"),
    **dict.fromkeys(("ushort", "uint16"), "u2"),
    **dict.fromkeys(("int", "int32"), "i4"),
    **dict.fromkeys(("uint", "uint32"), "u4"),
    **dict.fromkeys(("float", "float32"), "f4"),
    **dict.fromkeys(("double", "float64"), "f8"),
}
# How many values each OBJ vertex line needs, and keeps.
_OBJ_COMPONENTS = {"v": (3, 3), "vt": (1, 2), "vn": (3, 3)}
_UV_NAMES = (("s", "t"), ("u", "v"), ("texture_u", "texture_v"), ("texture_s", "texture_t"))


def read(path) -> dict:
    """Reads an .obj or .ply file into arrays (see the module docstring).

    Raises:
        OSError: The file can't be read.
        ValueError: It isn't a mesh Kiln can read, or it refers to missing data.
    """
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix not in (".obj", ".ply"):
        raise ValueError(
            f"Kiln reads .obj or .ply meshes, not {suffix or 'files without a suffix'}"
        )
    try:
        if suffix == ".obj":
            return _read_obj(path.read_text())
        return _read_ply(path.read_bytes())
    except (IndexError, KeyError, TypeError) as error:  # a malformed line or header
        raise ValueError(f"not a valid {suffix} file ({type(error).__name__}: {error})") from error


def _fan(corners: list) -> list:
    """The triangles of a convex polygon, as a fan from its first corner."""
    return [i for k in range(1, len(corners) - 1) for i in (corners[0], corners[k], corners[k + 1])]


def _read_obj(text: str) -> dict:
    lists = {"v": [], "vt": [], "vn": []}
    corners, indices = {}, []  # (v, vt, vn) -> vertex index
    for number, line in enumerate(text.splitlines(), 1):
        words = line.split("#", 1)[0].split()
        if not words:
            continue
        tag = words[0]
        if tag in lists:
            least, keep = _OBJ_COMPONENTS[tag]
            if len(words) - 1 < least:
                raise ValueError(f"line {number}: {tag} needs at least {least} numbers: {line}")
            lists[tag].append((words[1:] + ["0"])[:keep])
        elif tag == "f":
            face = []
            for corner in words[1:]:
                refs = (corner.split("/") + ["", ""])[:3]
                key = tuple(
                    _obj_index(ref, len(lists[kind]), number, kind) if ref else -1
                    for ref, kind in zip(refs, ("v", "vt", "vn"), strict=True)
                )
                face.append(corners.setdefault(key, len(corners)))
            indices += _fan(face)
    positions = np.array(lists["v"], np.float32).reshape(-1, 3)
    if not corners:  # no faces: a point cloud
        return {"vertices": positions}
    keys = np.array(list(corners), np.int64).reshape(-1, 3)
    out: dict[str, np.ndarray] = {"vertices": positions[keys[:, 0]]}
    for column, kind, name in ((1, "vt", "tex_coords"), (2, "vn", "normals")):
        used = keys[:, column] >= 0
        if used.any():
            values = np.array(lists[kind], np.float32)[np.maximum(keys[:, column], 0)]
            if kind == "vt":
                values[:, 1] = 1.0 - values[:, 1]  # Kiln's v = 0 is the top
            out[name] = np.where(used[:, None], values, np.float32(0.0))
    out["indices"] = np.array(indices, np.int64)
    return out


def _obj_index(ref: str, count: int, number: int, kind: str) -> int:
    i = int(ref)
    index = i - 1 if i > 0 else count + i
    if not 0 <= index < count:
        raise ValueError(f"line {number}: f refers to {kind} index {i}, but there are {count}")
    return index


def _read_ply(data: bytes) -> dict:
    end = data.find(b"end_header")
    if not data.startswith(b"ply") or end < 0:
        raise ValueError("not a PLY file: it needs a 'ply' ... 'end_header' header")
    body = data[data.index(b"\n", end) + 1 :]
    form, elements = None, []  # (name, count, [(property, type, list item type or None)])
    for words in (line.split() for line in data[:end].decode("ascii", "replace").splitlines()):
        if words[:1] == ["format"]:
            form = words[1]
        elif words[:1] == ["element"]:
            elements.append((words[1], int(words[2]), []))
        elif words[:1] == ["property"] and elements:
            listed = words[1] == "list"
            prop = (words[4], words[2], words[3]) if listed else (words[2], words[1], None)
            elements[-1][2].append(prop)
    if form not in ("ascii", "binary_little_endian"):
        raise ValueError(
            f"PLY format {form} isn't supported: Kiln reads ascii and binary_little_endian"
        )
    tokens = body.split() if form == "ascii" else None
    at, found = 0, {}
    for name, count, props in elements:
        if all(item is None for *_, item in props):  # a table of numbers: one numpy read
            if tokens is None:
                dtype = np.dtype([(p, "<" + _PLY_TYPES[kind]) for p, kind, _ in props])
                _check_size(len(body), at + dtype.itemsize * count, name)
                table = np.frombuffer(body, dtype, count, at)
                at += dtype.itemsize * count
                found[name] = {p: table[p].astype(np.float64) for p, *_ in props}
            else:
                n = count * len(props)
                _check_size(len(tokens), at + n, name)
                table = np.array(tokens[at : at + n], np.float64).reshape(count, len(props))
                at += n
                found[name] = {p: table[:, i] for i, (p, *_) in enumerate(props)}
        else:
            found[name], at = _ply_lists(tokens, body, at, count, props, name)
        found[name]["types"] = {p: kind for p, kind, _ in props}
    return _ply_mesh(found)


def _ply_lists(tokens, body: bytes, at: int, count: int, props: list, name: str):
    """Reads an element with list properties (faces): property -> one array per row."""
    if len(props) == 1 and count:  # all rows the same length (triangles, say): one numpy read
        prop, kind, item = props[0]
        if tokens is None:
            _check_size(len(body), at + np.dtype(_PLY_TYPES[kind]).itemsize, name)
            k = int(np.frombuffer(body, "<" + _PLY_TYPES[kind], 1, at)[0])
            dtype = np.dtype([("n", "<" + _PLY_TYPES[kind]), ("i", "<" + _PLY_TYPES[item], (k,))])
            if at + dtype.itemsize * count <= len(body):
                table = np.frombuffer(body, dtype, count, at)
                if (table["n"] == k).all():
                    return {prop: table["i"].astype(np.int64)}, at + dtype.itemsize * count
        else:
            _check_size(len(tokens), at + 1, name)
            k, n = int(tokens[at]), count * (int(tokens[at]) + 1)
            table = np.array(tokens[at : at + n], np.float64)
            if len(table) == n and (table.reshape(count, k + 1)[:, 0] == k).all():
                return {prop: table.reshape(count, k + 1)[:, 1:].astype(np.int64)}, at + n
    rows = {p: [] for p, *_ in props}
    for _ in range(count):
        for p, kind, item in props:
            n, at = _ply_values(tokens, body, at, _PLY_TYPES[kind], 1, name)
            if item is not None:
                n, at = _ply_values(tokens, body, at, _PLY_TYPES[item], int(n[0]), name)
            rows[p].append(n.astype(np.int64) if item is not None else n[0])
    return rows, at


def _ply_values(tokens, body: bytes, at: int, dtype: str, n: int, name: str):
    """Reads n values of a PLY type at ``at``: tokens (ascii) or bytes (binary)."""
    if tokens is not None:
        _check_size(len(tokens), at + n, name)
        return np.array(tokens[at : at + n], np.float64).astype(dtype), at + n
    end = at + np.dtype(dtype).itemsize * n
    _check_size(len(body), end, name)
    return np.frombuffer(body, "<" + dtype, n, at), end


def _check_size(have: int, need: int, name: str) -> None:
    if need > have:
        raise ValueError(f"the PLY file ends inside its {name} element (it is cut short)")


def _ply_mesh(found: dict) -> dict:
    vertex = found.get("vertex", {"types": {}})
    if not {"x", "y", "z"} <= set(vertex):
        raise ValueError("the PLY file has no vertex element with x, y and z")

    def columns(*names):
        return np.column_stack([vertex[n] for n in names]) if set(names) <= set(vertex) else None

    xyz = np.column_stack([vertex["x"], vertex["y"], vertex["z"]])  # checked above
    out: dict[str, np.ndarray] = {"vertices": xyz.astype(np.float32)}
    if (normals := columns("nx", "ny", "nz")) is not None:
        out["normals"] = normals.astype(np.float32)
    if (rgb := columns("red", "green", "blue")) is not None:
        floats = _PLY_TYPES[vertex["types"]["red"]][0] == "f"  # float and double: 0-1
        alpha = vertex.get("alpha", np.full(len(rgb), 1.0 if floats else 255))
        rgba = np.column_stack((rgb, alpha))
        out["colors"] = (rgba * 255 if floats else rgba).astype(np.float32)
    for u, v in _UV_NAMES:
        if (uv := columns(u, v)) is not None:
            out["tex_coords"] = np.column_stack((uv[:, 0], 1.0 - uv[:, 1])).astype(np.float32)
            break
    face = found.get("face", {})
    faces = next((face[n] for n in ("vertex_indices", "vertex_index") if n in face), None)
    if faces is not None:
        if isinstance(faces, np.ndarray):  # every face the same size
            k = faces.shape[1]
            fan = [faces[:, [0, j, j + 1]] for j in range(1, k - 1)]
            out["indices"] = np.stack(fan, 1).reshape(-1) if fan else np.empty(0, np.int64)
        else:
            out["indices"] = np.array([i for f in faces for i in _fan(f.tolist())], np.int64)
        n = len(out["vertices"])
        if len(out["indices"]) and not 0 <= out["indices"].min() <= out["indices"].max() < n:
            raise ValueError(f"a face refers to a vertex outside the {n} vertices")
    return out
