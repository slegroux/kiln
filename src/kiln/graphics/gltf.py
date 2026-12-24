"""A small numpy reader for glTF 2.0 models, .glb or .gltf (``kiln.Model``).

``read(path)`` returns one ``Part`` per material: the triangles of every mesh of the scene that
wears it, moved to where the scene puts them. It reads positions, normals, the first texture
coordinates and vertex colours, and of a material its colour, metal, roughness, their pictures
and the normal map. Lines and points, animation, skins, lights, cameras, glowing and
see-through effects are left out. A file that needs an extension (a compressed mesh, most
often) raises an error that names it.
"""

import base64
import io
import json
import struct
from dataclasses import dataclass
from os import PathLike
from pathlib import Path
from urllib.parse import unquote

import numpy as np
from PIL import Image as _PILImage

_TYPES = {5120: "i1", 5121: "u1", 5122: "<i2", 5123: "<u2", 5125: "<u4", 5126: "<f4"}
_WIDTHS = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}
_TRIANGLES, _STRIP, _FAN = 4, 5, 6


@dataclass
class Part:
    """The triangles that wear one material.

    Attributes:
        vertices: ``(n, 3)`` positions; ``normals``: ``(n, 3)`` unit vectors.
        tex_coords: ``(n, 2)``, v = 0 at the top.
        colors: ``(n, 4)`` colours, 0-255, as screens store them.
        indices: Three a triangle.
        color: The material's colour as four floats in [0, 1], as screens store it.
        metal: 0 to 1; ``rough``: 0 to 1.
        picture: The colour's ``(h, w, 4)`` picture of bytes, or None.
        rough_picture: Roughness in its green and metal in its blue, or None.
        bump_picture: The normal map, or None.
        bump: The normal map's strength.
    """

    vertices: np.ndarray
    normals: np.ndarray
    tex_coords: np.ndarray
    colors: np.ndarray
    indices: np.ndarray
    color: tuple[float, float, float, float]
    metal: float
    rough: float
    picture: np.ndarray | None
    rough_picture: np.ndarray | None
    bump_picture: np.ndarray | None
    bump: float


def read(path: str | PathLike, name: str | None = None) -> list[Part]:
    """Reads a model (see the module docstring).

    Args:
        path: A .glb or .gltf file.
        name: Only the node of this name and what hangs from it, at the origin; None for all.

    Raises:
        OSError: The file, or one it points to, can't be read.
        ValueError: It isn't a glTF 2.0 model Kiln can read, or has no node ``name``.
    """
    path = Path(path)
    if path.suffix.lower() not in (".glb", ".gltf"):
        raise ValueError(f"Kiln reads .glb or .gltf models, not {path.name}")
    data = path.read_bytes()
    try:
        return _File(path, data).parts(name)
    except (IndexError, KeyError, TypeError, struct.error, AttributeError) as error:
        raise ValueError(
            f"{path.name} is not a valid glTF model ({type(error).__name__}: {error})"
        ) from error


def _to_stored(linear) -> np.ndarray:
    """glTF's colour numbers are light; the ones Kiln draws with are as screens store them."""
    return np.clip(np.asarray(linear, float), 0, 1) ** (1 / 2.2)


def _placement(node: dict) -> np.ndarray:
    """A node's 4x4 matrix, rows first."""
    if "matrix" in node:
        return np.array(node["matrix"], float).reshape(4, 4).T
    x, y, z, w = node.get("rotation", (0, 0, 0, 1))
    turn = np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )
    m = np.eye(4)
    m[:3, :3] = turn * np.array(node.get("scale", (1, 1, 1)), float)
    m[:3, 3] = node.get("translation", (0, 0, 0))
    return m


def _flat_normals(vertices: np.ndarray, indices: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Every triangle's own three corners and their normal, for a mesh that has none."""
    corners = vertices[indices].reshape(-1, 3, 3)
    n = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-20)
    return corners.reshape(-1, 3), np.repeat(n, 3, axis=0)


class _File:
    def __init__(self, path: Path, data: bytes) -> None:
        self.path = path
        self.binary = None
        if data[:4] == b"glTF":
            version, total = struct.unpack_from("<II", data, 4)
            if version != 2 or total > len(data):
                raise ValueError(f"{path.name} is cut short, or not glTF 2.0")
            at, text = 12, None
            while at + 8 <= total:
                size, kind = struct.unpack_from("<I4s", data, at)
                chunk = data[at + 8 : at + 8 + size]
                if kind == b"JSON":
                    text = chunk
                elif kind == b"BIN\0" and self.binary is None:
                    self.binary = chunk
                at += 8 + size
        else:
            text = data
        try:
            self.json = json.loads(text or b"")
        except ValueError:
            raise ValueError(f"{path.name} is not a glTF model") from None
        needed = self.json.get("extensionsRequired")
        if needed:
            raise ValueError(
                f"{path.name} needs glTF extensions Kiln doesn't read: {', '.join(needed)}; "
                "save it again without them (without mesh compression, say)"
            )
        self.buffers = {}
        self.pictures = {}

    def uri(self, uri: str) -> bytes:
        if uri.startswith("data:"):
            return base64.b64decode(uri.partition(",")[2])
        return (self.path.parent / unquote(uri)).read_bytes()

    def view(self, index: int) -> tuple[bytes, int, int | None]:
        """A buffer view: its buffer's bytes, where it starts and its stride."""
        view = self.json["bufferViews"][index]
        which = view["buffer"]
        if which not in self.buffers:
            uri = self.json["buffers"][which].get("uri")
            self.buffers[which] = self.binary if uri is None else self.uri(uri)
        return self.buffers[which], view.get("byteOffset", 0), view.get("byteStride")

    def accessor(self, index: int) -> np.ndarray:
        """An accessor's ``(count, width)`` values, whole numbers brought to 0-1 if so marked."""
        a = self.json["accessors"][index]
        if "sparse" in a:
            raise ValueError(f"{self.path.name} has sparse accessors, which Kiln doesn't read")
        kind = np.dtype(_TYPES[a["componentType"]])
        width, count = _WIDTHS[a["type"]], a["count"]
        if "bufferView" not in a:
            return np.zeros((count, width), kind)
        data, start, stride = self.view(a["bufferView"])
        start += a.get("byteOffset", 0)
        size = kind.itemsize * width
        stride = stride or size
        if count and start + stride * (count - 1) + size > len(data):
            raise ValueError(f"{self.path.name} is cut short")
        values = np.ndarray((count, width), kind, data, start, (stride, kind.itemsize))
        if a.get("normalized"):
            return np.maximum(values / float(np.iinfo(kind).max), -1.0)
        return values

    def picture(self, use: dict | None) -> np.ndarray | None:
        """The picture a material uses, as ``(h, w, 4)`` bytes."""
        if use is None:
            return None
        if use.get("texCoord", 0):
            raise ValueError(f"{self.path.name} uses a second set of texture coordinates")
        source = self.json["textures"][use["index"]]["source"]
        if source not in self.pictures:
            image = self.json["images"][source]
            if "uri" in image:
                data = self.uri(image["uri"])
            else:
                whole, start, _ = self.view(image["bufferView"])
                length = self.json["bufferViews"][image["bufferView"]]["byteLength"]
                data = whole[start : start + length]
            with _PILImage.open(io.BytesIO(data)) as opened:
                self.pictures[source] = np.array(opened.convert("RGBA"))
        return self.pictures[source]

    def nodes(self, name: str | None) -> list[tuple[int, np.ndarray]]:
        """Every node to draw with its place in the scene."""
        nodes = self.json.get("nodes", [])
        if name is None:
            scenes = self.json.get("scenes")
            roots = scenes[self.json.get("scene", 0)].get("nodes", []) if scenes else []
            if not scenes:
                children = {c for n in nodes for c in n.get("children", ())}
                roots = [i for i in range(len(nodes)) if i not in children]
            open_nodes = [(i, _placement(nodes[i])) for i in roots]
        else:
            names = [n.get("name") for n in nodes]
            if name not in names:
                have = ", ".join(sorted({n for n in names if n})) or "none"
                raise ValueError(f"{self.path.name} has no node {name!r}; its names are {have}")
            place = _placement(nodes[names.index(name)])
            place[:3, 3] = 0
            open_nodes = [(names.index(name), place)]
        found = []
        while open_nodes:
            i, place = open_nodes.pop()
            found.append((i, place))
            if len(found) > len(nodes):
                raise ValueError(f"{self.path.name} has nodes that hang from each other")
            open_nodes += [(c, place @ _placement(nodes[c])) for c in nodes[i].get("children", ())]
        return found

    def parts(self, name: str | None) -> list[Part]:
        by_material = {}
        for i, place in self.nodes(name):
            mesh = self.json["nodes"][i].get("mesh")
            if mesh is None:
                continue
            for primitive in self.json["meshes"][mesh]["primitives"]:
                arrays = self.triangles(primitive, place)
                if arrays is not None:
                    by_material.setdefault(primitive.get("material"), []).append(arrays)
        if not by_material:
            raise ValueError(f"{self.path.name} has no triangles to draw")
        return [self.part(m, arrays) for m, arrays in by_material.items()]

    def triangles(self, primitive: dict, place: np.ndarray) -> tuple | None:
        """A primitive's vertices, normals, uvs, colours and indices, moved into place."""
        mode = primitive.get("mode", _TRIANGLES)
        if mode not in (_TRIANGLES, _STRIP, _FAN):
            return None
        attributes = primitive["attributes"]
        vertices = self.accessor(attributes["POSITION"]).astype(float)
        n = len(vertices)
        if "indices" in primitive:
            indices = self.accessor(primitive["indices"]).ravel().astype(np.int64)
        else:
            indices = np.arange(n)
        if mode != _TRIANGLES:
            k = np.arange(max(len(indices) - 2, 0))
            if mode == _FAN:
                corners = np.stack([0 * k, k + 1, k + 2], 1)
            else:  # a strip turns every other triangle over
                corners = np.stack([k, k + 1 + k % 2, k + 2 - k % 2], 1)
            indices = indices[corners.ravel()]
        indices = indices[: len(indices) // 3 * 3]
        if not len(indices):
            return None
        if indices.max() >= n:
            raise ValueError(f"{self.path.name} has a triangle with a corner that isn't there")

        def column(key: str, width: int, default: float) -> np.ndarray:
            if key not in attributes:
                return np.full((n, width), default)
            values = self.accessor(attributes[key]).astype(float)
            if len(values) != n:
                raise ValueError(f"{self.path.name} has {len(values)} {key} for {n} vertices")
            return values

        uvs = column("TEXCOORD_0", 2, 0.0)
        colors = column("COLOR_0", 4, 1.0)
        if colors.shape[1] == 3:
            colors = np.concatenate([colors, np.ones((n, 1))], 1)
        if "NORMAL" in attributes:
            normals = column("NORMAL", 3, 0.0)
        else:
            vertices, normals = _flat_normals(vertices, indices)
            uvs, colors = uvs[indices], colors[indices]
            indices = np.arange(len(vertices))
        turn = place[:3, :3]
        vertices = vertices @ turn.T + place[:3, 3]
        size = np.linalg.det(turn)
        if size:  # a normal goes by the inverse transpose
            normals = normals @ np.linalg.inv(turn)
        normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-20)
        if size < 0:  # a mirrored node turns its triangles over
            indices = indices.reshape(-1, 3)[:, ::-1].ravel()
        colors = np.concatenate([_to_stored(colors[:, :3]), np.clip(colors[:, 3:], 0, 1)], 1)
        return vertices, normals, uvs, colors * 255, indices

    def part(self, index: int | None, arrays: list[tuple]) -> Part:
        """One material's triangles as one."""
        starts = np.cumsum([0, *(len(a[0]) for a in arrays)])
        vertices, normals, uvs, colors = (np.concatenate([a[k] for a in arrays]) for k in range(4))
        indices = np.concatenate([a[4] + s for a, s in zip(arrays, starts, strict=False)])
        material = {} if index is None else self.json["materials"][index]
        look = material.get("pbrMetallicRoughness", {})
        r, g, b, a = look.get("baseColorFactor", (1, 1, 1, 1))
        if material.get("alphaMode", "OPAQUE") == "OPAQUE":
            a = 1.0
        red, green, blue = _to_stored((r, g, b)).tolist()
        picture = self.picture(look.get("baseColorTexture"))
        mode = material.get("alphaMode", "OPAQUE")
        if picture is not None and mode != "BLEND":  # see-through or not, nothing between
            picture = picture.copy()
            cut = 0 if mode == "OPAQUE" else material.get("alphaCutoff", 0.5) * 255
            picture[..., 3] = np.where(picture[..., 3] >= cut, 255, 0)
        plain = 0.0 if index is None else 1.0  # glTF's own defaults, but a bare mesh isn't metal
        return Part(
            vertices=vertices.astype(np.float32),
            normals=normals.astype(np.float32),
            tex_coords=uvs.astype(np.float32),
            colors=colors,
            indices=indices.astype(np.uint32),
            color=(red, green, blue, float(a)),
            metal=float(look.get("metallicFactor", plain)),
            rough=float(look.get("roughnessFactor", 1.0)),
            picture=picture,
            rough_picture=self.picture(look.get("metallicRoughnessTexture")),
            bump_picture=self.picture(material.get("normalTexture")),
            bump=float(material.get("normalTexture", {}).get("scale", 1.0)),
        )
