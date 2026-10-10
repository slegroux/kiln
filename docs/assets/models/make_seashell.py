"""Writes seashell.ply, the Meshes tutorial's model: a parametric shell, with normals.

Generated, not scanned, so it is free to use (CC0). Run from this folder with
``uv run python make_seashell.py``; the result is a binary little-endian PLY.
"""

import numpy as np

U, V = 36, 120  # around the tube, along the spiral
u = np.linspace(0, 2 * np.pi, U)
v = np.linspace(0.3, 6 * np.pi, V)
u, v = np.meshgrid(u, v)  # rows along the spiral
grow = np.exp(v / (6 * np.pi))
x = 2 * (1 - grow) * np.cos(v) * np.cos(u / 2) ** 2
y = 2 * (grow - 1) * np.sin(v) * np.cos(u / 2) ** 2
z = 1 - np.exp(v / (3 * np.pi)) - np.sin(u) + grow * np.sin(u)
points = np.stack((x, y, z), -1)
# Normals: the cross product of the surface's two tangents.
du = np.gradient(points, axis=1)
dv = np.gradient(points, axis=0)
normals = np.cross(du, dv)
normals /= np.maximum(np.linalg.norm(normals, axis=-1, keepdims=True), 1e-9)
points, normals = points.reshape(-1, 3), normals.reshape(-1, 3)
a = (np.arange(V - 1)[:, None] * U + np.arange(U - 1)[None, :]).ravel()
faces = np.stack((a, a + 1, a + U + 1, a, a + U + 1, a + U), 1).reshape(-1, 3)

header = (
    "ply\nformat binary_little_endian 1.0\ncomment a parametric seashell, CC0\n"
    f"element vertex {len(points)}\n"
    + "".join(f"property float {p}\n" for p in ("x", "y", "z", "nx", "ny", "nz"))
    + f"element face {len(faces)}\nproperty list uchar int vertex_indices\nend_header\n"
)
vertex = np.hstack((points, normals)).astype("<f4")
face = np.zeros(len(faces), [("n", "u1"), ("i", "<i4", (3,))])
face["n"], face["i"] = 3, faces
with open("seashell.ply", "wb") as f:
    f.write(header.encode())
    f.write(vertex.tobytes())
    f.write(face.tobytes())
print(f"seashell.ply: {len(points)} vertices, {len(faces)} triangles")
