"""Triangles of a room scan for collisions: GLB (binary glTF 2.0) or OBJ, no extra packages.

The cameras draw the file itself (three.js GLTFLoader / OBJLoader, see arena/world.py); Python
only needs where the surfaces are. Handles what typical scans use: triangle meshes and a node
hierarchy with TRS or matrix transforms. Draco / meshopt-compressed GLB is not supported.
"""
from __future__ import annotations

import json
import struct
from typing import Tuple

import numpy as np

_CTYPE = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
_NCOMP = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}


def _read_glb(path: str):
    data = open(path, "rb").read()
    if data[:4] != b"glTF":
        raise ValueError(f"{path}: not a binary glTF (.glb)")
    off, js, binchunk = 12, None, b""
    while off < len(data):
        length, ctype = struct.unpack_from("<II", data, off)
        chunk = data[off + 8: off + 8 + length]
        if ctype == 0x4E4F534A:
            js = json.loads(chunk)
        elif ctype == 0x004E4942:
            binchunk = chunk
        off += 8 + length
    return js, binchunk


def _accessor(js, binchunk, idx) -> np.ndarray:
    acc = js["accessors"][idx]
    bv = js["bufferViews"][acc["bufferView"]]
    dtype = np.dtype(_CTYPE[acc["componentType"]])
    n = _NCOMP[acc["type"]]
    start = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
    stride = bv.get("byteStride", 0) or dtype.itemsize * n
    count = acc["count"]
    if stride == dtype.itemsize * n:
        arr = np.frombuffer(binchunk, dtype, count * n, start).reshape(count, n)
    else:
        raw = np.frombuffer(binchunk, np.uint8, stride * (count - 1) + dtype.itemsize * n, start)
        arr = np.lib.stride_tricks.as_strided(raw, (count, dtype.itemsize * n), (stride, 1))
        arr = arr.copy().view(dtype).reshape(count, n)
    arr = arr.astype(np.float64 if dtype == np.float32 else np.int64)
    if acc.get("normalized") and dtype != np.float32:
        arr = arr / float(np.iinfo(dtype).max)
    return arr


def _node_matrix(node) -> np.ndarray:
    if "matrix" in node:
        return np.array(node["matrix"], np.float64).reshape(4, 4).T
    t = np.array(node.get("translation", [0, 0, 0]), np.float64)
    x, y, z, w = node.get("rotation", [0, 0, 0, 1])
    s = np.array(node.get("scale", [1, 1, 1]), np.float64)
    r = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                  [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                  [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    m = np.eye(4)
    m[:3, :3] = r * s[None, :]
    m[:3, 3] = t
    return m


def _mm(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Matrix product without BLAS (see _cofactor)."""
    return np.einsum("ij,jk->ik", a, b, optimize=False)


def load_triangles(path: str) -> Tuple[np.ndarray, np.ndarray]:
    """Vertices (n x 3, the file's own axes) and triangles (m x 3) of a .glb or .obj."""
    if path.lower().endswith(".obj"):
        return _obj(path)
    if not path.lower().endswith(".glb"):
        raise ValueError(f"{path}: scans must be .glb or .obj")
    js, binchunk = _read_glb(path)
    req = set(js.get("extensionsRequired", []))
    if req & {"KHR_draco_mesh_compression", "EXT_meshopt_compression"}:
        raise RuntimeError(f"{path}: compressed glTF ({req}) not supported; use an uncompressed export")
    Vs, Fs, count = [], [], 0

    def visit(ni, parent):
        nonlocal count
        node = js["nodes"][ni]
        m = _mm(parent, _node_matrix(node))
        if "mesh" in node:
            for prim in js["meshes"][node["mesh"]]["primitives"]:
                if prim.get("mode", 4) != 4:
                    continue
                v = _accessor(js, binchunk, prim["attributes"]["POSITION"])
                v = _mm(v, m[:3, :3].T) + m[:3, 3]
                idx = (_accessor(js, binchunk, prim["indices"]).reshape(-1, 3) if "indices" in prim
                       else np.arange(len(v)).reshape(-1, 3))
                Vs.append(v)
                Fs.append(idx + count)
                count += len(v)
        for c in node.get("children", []):
            visit(c, m)

    for root in js["scenes"][js.get("scene", 0)]["nodes"]:
        visit(root, np.eye(4))
    return np.concatenate(Vs), np.concatenate(Fs)


def _obj(path: str) -> Tuple[np.ndarray, np.ndarray]:
    verts, faces = [], []
    with open(path) as f:
        for line in f:
            if line.startswith("v "):
                verts.append(line.split()[1:4])
            elif line.startswith("f "):
                idx = [int(t.split("/")[0]) for t in line.split()[1:]]
                for k in range(1, len(idx) - 1):          # fan-triangulate polygons
                    faces.append((idx[0], idx[k], idx[k + 1]))
    v = np.array(verts, np.float64)
    fc = np.array(faces, np.int64)
    return v, np.where(fc < 0, fc + len(v) + 1, fc) - 1
