"""
The arena's world: one tree of objects that both Python and the browser use.

Every scene (the procedural office, a scanned apartment) builds itself into a ``World``: bodies
with a pose and a list of shapes. The same shapes go to three.js as ``scene3d.json`` (the robot
cameras and the web UI's 3D view draw them, arena/web/scene_loader.js), and Python turns their
collision parts into grids for bumps, ``front_m``, the map and the judge's line of sight.

scene3d.json:
  {"flat": bool, "robot": id, "dynamic": [ids], "cam": {...},
   "bodies": [{"id", "pos", "orn", "shapes": [{"g": box|sphere|cyl|mesh|file, size fields,
                                               "rgba", "tex", "pos", "orn"}]}]}
  box "size" = full extents; cyl "r", "l" (axis z); mesh "v", "i", "uv", "n" (flat arrays);
  file "url" (.glb/.gltf/.obj) and "scale". Shape pos/orn are relative to the body; z up, metres,
  quaternions [x, y, z, w]. Files and textures are URLs under /files/ (the project folder).

Colliders (Python only): {"g": box|cyl|sphere|tris, "pos", "orn", size fields}; "tris" carries
vertices "V" (n x 3) and faces "F" (m x 3) in the body frame. Robots are bodies with
``dynamic=True``; they are not in the static grids, the engine checks them against each other.
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# ------------------------------------------------------------------ rotations
def quat_from_euler(roll: float, pitch: float, yaw: float) -> List[float]:
    """[x, y, z, w] of R = Rz(yaw) Ry(pitch) Rx(roll) (same convention as ROS / URDF rpy)."""
    cr, sr = math.cos(roll / 2), math.sin(roll / 2)
    cp, sp = math.cos(pitch / 2), math.sin(pitch / 2)
    cy, sy = math.cos(yaw / 2), math.sin(yaw / 2)
    return [sr * cp * cy - cr * sp * sy, cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy, cr * cp * cy + sr * sp * sy]


def quat_yaw(yaw: float) -> List[float]:
    return [0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2)]


def quat_matrix(q: Sequence[float]) -> np.ndarray:
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def url(path: str) -> Optional[str]:
    """/files/... URL of a file inside the project folder (None outside it)."""
    path = os.path.abspath(path)
    if not path.startswith(ROOT + os.sep):
        return None
    return "/files/" + os.path.relpath(path, ROOT).replace(os.sep, "/")


@dataclass
class Body:
    id: int
    pos: List[float]
    orn: List[float]
    shapes: List[dict] = field(default_factory=list)       # what the cameras see (scene3d)
    colliders: List[dict] = field(default_factory=list)    # what the robots bump into
    dynamic: bool = False


class Grid:
    """2D grid over a height band: ``occ[j, i]`` True where something solid is, ``label`` = its body."""

    def __init__(self, bounds, res: float):
        x0, y0, x1, y1 = bounds
        self.res = res
        self.origin = (x0, y0)
        self.w = max(1, int(math.ceil((x1 - x0) / res)))
        self.h = max(1, int(math.ceil((y1 - y0) / res)))
        self.occ = np.zeros((self.h, self.w), bool)
        self.label = np.full((self.h, self.w), -1, np.int32)

    def mark(self, xy: np.ndarray, body: int) -> None:
        if not len(xy):
            return
        i = np.floor((xy[:, 0] - self.origin[0]) / self.res).astype(np.int64)
        j = np.floor((xy[:, 1] - self.origin[1]) / self.res).astype(np.int64)
        ok = (i >= 0) & (i < self.w) & (j >= 0) & (j < self.h)
        self.occ[j[ok], i[ok]] = True
        self.label[j[ok], i[ok]] = body

    def centres(self, xmin, ymin, xmax, ymax):
        """Cell indices and centres of the cells whose centre lies in the box."""
        i0 = max(0, int(math.floor((xmin - self.origin[0]) / self.res)))
        j0 = max(0, int(math.floor((ymin - self.origin[1]) / self.res)))
        i1 = min(self.w - 1, int(math.ceil((xmax - self.origin[0]) / self.res)))
        j1 = min(self.h - 1, int(math.ceil((ymax - self.origin[1]) / self.res)))
        if i1 < i0 or j1 < j0:
            return None
        ii, jj = np.meshgrid(np.arange(i0, i1 + 1), np.arange(j0, j1 + 1))
        ii, jj = ii.ravel(), jj.ravel()
        return ii, jj, self.origin[0] + (ii + 0.5) * self.res, self.origin[1] + (jj + 0.5) * self.res

    def lookup(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Body id at each point (-1 = free or outside)."""
        i = np.floor((x - self.origin[0]) / self.res).astype(np.int64)
        j = np.floor((y - self.origin[1]) / self.res).astype(np.int64)
        ok = (i >= 0) & (i < self.w) & (j >= 0) & (j < self.h)
        out = np.full(x.shape, -1, np.int32)
        out[ok] = self.label[j[ok], i[ok]]
        return out


class World:
    def __init__(self):
        self.bodies: Dict[int, Body] = {}
        self.floor_cut = 0.0         # scans: solid parts below this height are the floor (drive over them)
        self.flat = False            # flat lighting in the cameras (dark scans)

    # ------------------------------------------------------------ building
    def add(self, shapes: Sequence[dict] = (), colliders: Sequence[dict] = (), pos=(0, 0, 0),
            orn=(0, 0, 0, 1), dynamic: bool = False) -> int:
        bid = len(self.bodies)
        self.bodies[bid] = Body(bid, [float(v) for v in pos], [float(v) for v in orn], list(shapes),
                                list(colliders), dynamic)
        return bid

    def set_pose(self, bid: int, pos, orn) -> None:
        b = self.bodies[bid]
        b.pos, b.orn = [float(v) for v in pos], [float(v) for v in orn]

    def pose(self, bid: int):
        b = self.bodies[bid]
        return b.pos, b.orn

    # ------------------------------------------------------------ export
    def export(self, path: str, robot: Optional[int] = None, cam: Optional[dict] = None) -> str:
        bodies = []
        for b in self.bodies.values():
            if not b.shapes:
                continue
            bodies.append({"id": b.id, "pos": [round(v, 4) for v in b.pos], "orn": [round(v, 5) for v in b.orn],
                           "shapes": [_rounded(s) for s in b.shapes]})
        data = {"flat": self.flat, "robot": robot, "dynamic": [b.id for b in self.bodies.values() if b.dynamic],
                "cam": cam, "bodies": bodies}
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f, separators=(",", ":"))
        os.replace(tmp, path)
        return path

    # ------------------------------------------------------------ grids
    def grid(self, bounds, res: float, z_lo: float, z_hi: float) -> Grid:
        """Static solids between heights z_lo and z_hi, seen from above. A cell is solid when a
        primitive covers it (grown by half a cell, so thin walls are never missed) or a mesh
        triangle passes through it inside the band."""
        g = Grid(bounds, res)
        zs = np.linspace(z_lo, z_hi, max(2, int(math.ceil((z_hi - z_lo) / 0.04)) + 1))
        for b in self.bodies.values():
            if b.dynamic:
                continue
            br = quat_matrix(b.orn)
            bp = np.asarray(b.pos, float)
            for c in b.colliders:
                rot = br @ quat_matrix(c.get("orn", (0, 0, 0, 1)))
                pos = bp + br @ np.asarray(c.get("pos", (0, 0, 0)), float)
                if c["g"] == "tris":
                    _raster_tris(g, b.id, np.asarray(c["V"], float) @ br.T + bp, np.asarray(c["F"], np.int64),
                                 z_lo, z_hi)
                else:
                    _raster_prim(g, b.id, c, rot, pos, zs, res / 2)
        return g


def _rounded(s: dict) -> dict:
    out = {}
    for k, v in s.items():
        if k in ("v", "n", "uv"):
            out[k] = None if v is None else [round(float(x), 4) for x in v]
        elif k in ("pos", "size", "scale"):
            out[k] = [round(float(x), 4) for x in v]
        elif k in ("orn", "rgba"):
            out[k] = [round(float(x), 5) for x in v]
        else:
            out[k] = v
    return out


def _raster_prim(g: Grid, bid: int, c: dict, rot: np.ndarray, pos: np.ndarray, zs: np.ndarray,
                 grow: float) -> None:
    if c["g"] == "box":
        half = np.asarray(c["size"], float) / 2
        corners = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) * half
        ext = np.abs(corners @ rot.T).max(axis=0)
    elif c["g"] == "cyl":
        r, hl = float(c["r"]), float(c["l"]) / 2
        ax = rot[:, 2]
        ext = np.abs(ax) * hl + r * np.sqrt(np.maximum(0.0, 1 - ax * ax))
    elif c["g"] == "sphere":
        ext = np.full(3, float(c["r"]))
    else:
        raise ValueError(c["g"])
    lo, hi = pos - ext - grow, pos + ext + grow
    z = zs[(zs >= lo[2]) & (zs <= hi[2])]
    if not len(z):
        return
    cells = g.centres(lo[0], lo[1], hi[0], hi[1])
    if cells is None:
        return
    ii, jj, cx, cy = cells
    n = len(cx)
    pts = np.stack([np.repeat(cx, len(z)), np.repeat(cy, len(z)), np.tile(z, n)], axis=1)
    loc = (pts - pos) @ rot                    # into the shape's own frame
    if c["g"] == "box":
        inside = np.all(np.abs(loc) <= half + grow, axis=1)
    elif c["g"] == "cyl":
        inside = (np.hypot(loc[:, 0], loc[:, 1]) <= r + grow) & (np.abs(loc[:, 2]) <= hl + grow)
    else:
        inside = np.linalg.norm(loc, axis=1) <= float(c["r"]) + grow
    hit = inside.reshape(n, len(z)).any(axis=1)
    g.occ[jj[hit], ii[hit]] = True
    g.label[jj[hit], ii[hit]] = bid


def _raster_tris(g: Grid, bid: int, V: np.ndarray, F: np.ndarray, z_lo: float, z_hi: float) -> None:
    """Triangles of a scan: cut them with horizontal planes inside the band and mark the cuts;
    triangles too flat to meet a plane are sampled whole."""
    T = V[F]                                   # (m, 3, 3)
    tz = T[:, :, 2]
    keep = (tz.max(axis=1) >= z_lo) & (tz.min(axis=1) <= z_hi)
    T = T[keep]
    if not len(T):
        return
    step = g.res * 0.5
    dz = 0.03
    planes = np.arange(z_lo + dz / 2, z_hi, dz)
    for zp in planes:
        tz = T[:, :, 2]
        cross = (tz.min(axis=1) <= zp) & (tz.max(axis=1) >= zp)
        S = T[cross]
        if not len(S):
            continue
        pts = []
        for a, b in ((0, 1), (1, 2), (2, 0)):        # the points where each edge meets the plane
            za, zb = S[:, a, 2], S[:, b, 2]
            ok = (np.minimum(za, zb) <= zp) & (np.maximum(za, zb) >= zp) & (np.abs(zb - za) > 1e-9)
            t = np.where(ok, (zp - za) / np.where(ok, zb - za, 1.0), 0.0)
            p = S[:, a, :2] + (S[:, b, :2] - S[:, a, :2]) * t[:, None]
            pts.append((p, ok))
        # two crossing points per triangle: the first two edges that cross
        P = np.stack([p for p, _ in pts], axis=1)     # (k, 3, 2)
        OK = np.stack([ok for _, ok in pts], axis=1)  # (k, 3)
        order = np.argsort(~OK, axis=1, kind="stable")
        first = P[np.arange(len(P)), order[:, 0]]
        second = np.where(OK.sum(axis=1)[:, None] >= 2, P[np.arange(len(P)), order[:, 1]], first)
        _raster_segments(g, bid, first, second, step)
    flat = (T[:, :, 2].max(axis=1) - T[:, :, 2].min(axis=1)) < dz      # may fall between two planes
    if flat.any():
        _raster_flat(g, bid, T[flat], step)


def _raster_segments(g: Grid, bid: int, a: np.ndarray, b: np.ndarray, step: float) -> None:
    n = np.ceil(np.linalg.norm(b - a, axis=1) / step).astype(np.int64) + 1
    n = np.minimum(n, 4000)
    idx = np.repeat(np.arange(len(a)), n)
    k = np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)
    t = (k / np.maximum(n[idx] - 1, 1))[:, None]
    g.mark(a[idx] + (b[idx] - a[idx]) * t, bid)


def _raster_flat(g: Grid, bid: int, T: np.ndarray, step: float) -> None:
    e = np.maximum(np.linalg.norm(T[:, 1] - T[:, 0], axis=1), np.linalg.norm(T[:, 2] - T[:, 0], axis=1))
    n = np.minimum(np.ceil(e / step).astype(np.int64) + 1, 400)
    for m in np.unique(n):                     # barycentric lattice, one size per group
        S = T[n == m]
        u, v = np.meshgrid(np.arange(m + 1), np.arange(m + 1))
        sel = (u + v) <= m
        u, v = u[sel] / m, v[sel] / m
        pts = (S[:, None, 0, :2] + (S[:, None, 1, :2] - S[:, None, 0, :2]) * u[None, :, None]
               + (S[:, None, 2, :2] - S[:, None, 0, :2]) * v[None, :, None])
        g.mark(pts.reshape(-1, 2), bid)


# ------------------------------------------------------------------ robot body
# Waveshare WAVE ROVER (4WD, full metal): 194 x 168 mm outline, tyres 80 mm across and 42.5 mm wide.
# A Jetson Nano dev kit (100 x 80 x 29 mm) on the top plate, an RPLIDAR C1 (55.6 x 55.6 x 41.3 mm) above it,
# a USB webcam on a bracket on top of the lidar.
WHEEL_R = 0.04
WHEEL_X = 0.057                                # wheel centre |x|: wheelbase 114 mm, tyres nearly touching
WHEEL_Y, WHEEL_W = 0.0627, 0.0425              # wheel centre |y| and tyre width: 168 mm over the tyres
BASE_Z = WHEEL_R + 0.002
FOOTPRINT = (-0.097, 0.097, -0.084, 0.084)     # x min, x max, y min, y max in the robot frame (m)
DARK = [0.12, 0.12, 0.14, 1]
CAM_Z = 0.140                                  # webcam lens height over the axles (18 cm above the floor): on top of the lidar


def robot_shapes(color) -> List[dict]:
    """The standard rover, base frame at the wheel axles, modelled on the Waveshare WAVE ROVER:
    a narrow lower body between the wheels, a wider upper shell with slanted sides that reaches over
    the tyres, a flat top plate, big knobby tyres on dark rims with three silver spokes.
    On top: Jetson Nano, RPLIDAR C1 over it, webcam in front. The participant's colour runs round the
    edge of the top plate and on the lidar. Looks only: collisions use robot._PARTS."""
    col = list(color)
    metal, plate, black = [0.20, 0.21, 0.23, 1], [0.27, 0.28, 0.30, 1], [0.05, 0.05, 0.055, 1]
    silver, brass = [0.62, 0.63, 0.66, 1], [0.72, 0.60, 0.28, 1]
    up = [0, 0, 0, 1]
    zt = 0.048                                   # top of the metal lid (90 mm above the floor); its 8 mm thickness sits on the tyre tops
    TAIL_A = math.atan2(0.024, 0.045)            # slope of the back deck
    deck_q = quat_from_euler(0, -TAIL_A, 0)      # parts lying on the deck
    def deck(x, y, h):                           # a point h above the deck surface at (x, y)
        z = zt + 0.0015 - (-0.05 - x) * math.tan(TAIL_A)
        return [x - h * math.sin(TAIL_A), y, z + h * math.cos(TAIL_A)]
    s = [
        # lower body between the wheels, and its bumper with brass bolts at the front and back
        {"g": "box", "size": [0.150, 0.077, 0.026], "pos": [0, 0, -0.004], "orn": up, "rgba": metal},
        {"g": "box", "size": [0.012, 0.070, 0.014], "pos": [0.078, 0, -0.008], "orn": up, "rgba": black},
        {"g": "box", "size": [0.012, 0.070, 0.014], "pos": [-0.078, 0, -0.008], "orn": up, "rgba": black},
        # upper shell: a box under the plate, kept between the tyres (they must not cut into it)
        {"g": "box", "size": [0.099, 0.080, 0.031], "pos": [0, 0, zt - 0.0245], "orn": up, "rgba": metal},
        # sloped front deck: a mirror of the back one, without the antenna and buttons
        {"g": "box", "size": [0.051, 0.080, 0.003], "pos": [0.0725, 0, zt - 0.012], "orn": quat_from_euler(0, TAIL_A, 0),
         "rgba": metal},
        {"g": "box", "size": [0.045, 0.078, 0.022], "pos": [0.0725, 0, zt - 0.030], "orn": up, "rgba": black},
        {"g": "cyl", "r": 0.002, "l": 0.002, "pos": [0.0955, 0.025, zt - 0.034], "orn": quat_from_euler(0, math.pi / 2, 0),
         "rgba": silver},
        {"g": "cyl", "r": 0.002, "l": 0.002, "pos": [0.0955, -0.025, zt - 0.034], "orn": quat_from_euler(0, math.pi / 2, 0),
         "rgba": silver},
        # long sloped back deck (no vertical wall): from the shell top at x=-0.05 down to the tail; antenna and buttons on it
        {"g": "box", "size": [0.051, 0.080, 0.003], "pos": [-0.0725, 0, zt - 0.012], "orn": quat_from_euler(0, -TAIL_A, 0),
         "rgba": metal},
        {"g": "box", "size": [0.045, 0.078, 0.022], "pos": [-0.0725, 0, zt - 0.030], "orn": up, "rgba": black},
        {"g": "cyl", "r": 0.002, "l": 0.002, "pos": [-0.0955, 0.025, zt - 0.034], "orn": quat_from_euler(0, math.pi / 2, 0),
         "rgba": silver},
        {"g": "cyl", "r": 0.002, "l": 0.002, "pos": [-0.0955, -0.025, zt - 0.034], "orn": quat_from_euler(0, math.pi / 2, 0),
         "rgba": silver},
        # top plate, ending where the back deck starts sloping down (the participant colour is on the lidar cap)
        {"g": "box", "size": [0.100, 0.136, 0.008], "pos": [0, 0, zt - 0.004], "orn": up, "rgba": metal},   # one piece with the shell
        # black screws at the lid corners
    ] + [
        {"g": "cyl", "r": 0.0025, "l": 0.0015, "pos": [x, y, zt + 0.0006], "orn": up, "rgba": black}
        for x in (-0.044, 0.044) for y in (-0.060, 0.060)
    ] + [
        # bottom: battery cover with two silver brackets
        {"g": "box", "size": [0.110, 0.066, 0.002], "pos": [0, 0, -0.018], "orn": up, "rgba": plate},
        {"g": "box", "size": [0.008, 0.060, 0.002], "pos": [0.045, 0, -0.0195], "orn": up, "rgba": silver},
        {"g": "box", "size": [0.008, 0.060, 0.002], "pos": [-0.045, 0, -0.0195], "orn": up, "rgba": silver},
    ]
    zb = zt + 0.006                              # Jetson carrier board on 6 mm standoffs
    jx = 0.0                                     # Jetson and lidar right over the turning centre
    s += [
        # Jetson Nano: green carrier board, module, big black finned heatsink, I/O at the back edge
        {"g": "box", "size": [0.100, 0.080, 0.0016], "pos": [jx, 0, zb], "orn": up, "rgba": [0.05, 0.22, 0.12, 1]},
        {"g": "box", "size": [0.070, 0.045, 0.004], "pos": [jx + 0.005, 0, zb + 0.003], "orn": up, "rgba": [0.1, 0.1, 0.11, 1]},
        {"g": "box", "size": [0.060, 0.060, 0.006], "pos": [jx + 0.005, 0, zb + 0.008], "orn": up, "rgba": black},
        {"g": "box", "size": [0.018, 0.070, 0.015], "pos": [jx - 0.040, 0, zb + 0.008], "orn": up, "rgba": silver},
        {"g": "box", "size": [0.012, 0.015, 0.012], "pos": [jx + 0.042, 0.028, zb + 0.006], "orn": up, "rgba": black},
    ] + [
        {"g": "box", "size": [0.060, 0.0025, 0.016], "pos": [jx + 0.005, -0.027 + 0.006 * k, zb + 0.019], "orn": up,
         "rgba": black} for k in range(10)                       # heatsink fins
    ] + [
        {"g": "cyl", "r": 0.0022, "l": 0.006, "pos": [jx + dx, dy, zt + 0.006], "orn": up, "rgba": brass}
        for dx in (-0.043, 0.043) for dy in (-0.033, 0.033)       # standoffs
    ]
    zl = zb + 0.029                              # lidar plate on posts over the heatsink
    s += [
        # upper deck on four tall silver pillars at its corners, as on the real rover; the lidar sits on it
        {"g": "cyl", "r": 0.0028, "l": zl - zt, "pos": [jx + dx, dy, (zl + zt) / 2], "orn": up, "rgba": silver}
        for dx in (-0.052, 0.052) for dy in (-0.056, 0.056)
    ] + [
        {"g": "box", "size": [0.118, 0.124, 0.002], "pos": [jx, 0, zl], "orn": up, "rgba": black},
        # RPLIDAR C1: square base, round scanning head with a dark window
        {"g": "box", "size": [0.0556, 0.0556, 0.020], "pos": [jx, 0, zl + 0.011], "orn": up, "rgba": black},
        {"g": "cyl", "r": 0.0262, "l": 0.012, "pos": [jx, 0, zl + 0.027], "orn": up, "rgba": [0.02, 0.02, 0.02, 1]},
        {"g": "cyl", "r": 0.0262, "l": 0.008, "pos": [jx, 0, zl + 0.037], "orn": up, "rgba": [0.12, 0.12, 0.13, 1]},
        {"g": "cyl", "r": 0.018, "l": 0.002, "pos": [jx, 0, zl + 0.042], "orn": up, "rgba": col},
        # on the sloped back deck: antenna (right) sticking out back at 45 deg (tip ~9.5 cm, under the lidar plane),
        # a silver ring, a big grey power button and two small black slots (charge / switch)
        {"g": "cyl", "r": 0.0055, "l": 0.006, "pos": deck(-0.080, -0.035, 0.003), "orn": deck_q, "rgba": brass},
        {"g": "cyl", "r": 0.0045, "l": 0.040, "pos": [a + b for a, b in zip(deck(-0.080, -0.035, 0.005), [-0.0141, 0, 0.0141])],
         "orn": quat_from_euler(0, -math.pi / 4, 0), "rgba": black},
        {"g": "cyl", "r": 0.0065, "l": 0.002, "pos": deck(-0.074, -0.016, 0.001), "orn": deck_q, "rgba": silver},
        {"g": "cyl", "r": 0.0065, "l": 0.003, "pos": deck(-0.074, 0.002, 0.0015), "orn": deck_q, "rgba": [0.55, 0.56, 0.58, 1]},
        {"g": "box", "size": [0.007, 0.003, 0.002], "pos": deck(-0.074, 0.020, 0.001), "orn": deck_q, "rgba": black},
        {"g": "box", "size": [0.007, 0.003, 0.002], "pos": deck(-0.074, 0.028, 0.001), "orn": deck_q, "rgba": black},
        # USB webcam on a short bracket on top of the lidar head (lens = robot.RobotSpec.cam_offset)
        {"g": "box", "size": [0.020, 0.020, 0.003], "pos": [jx + 0.006, 0, zl + 0.0445], "orn": up, "rgba": black},
        {"g": "box", "size": [0.006, 0.014, 0.008], "pos": [jx + 0.006, 0, zl + 0.050], "orn": up, "rgba": black},
        {"g": "box", "size": [0.022, 0.075, 0.024], "pos": [0.010, 0, CAM_Z], "orn": up, "rgba": [0.09, 0.09, 0.1, 1]},
        {"g": "cyl", "r": 0.009, "l": 0.004, "pos": [0.022, 0, CAM_Z], "orn": quat_from_euler(0, math.pi / 2, 0),
         "rgba": [0.03, 0.03, 0.035, 1]},
        {"g": "cyl", "r": 0.0055, "l": 0.005, "pos": [0.023, 0, CAM_Z], "orn": quat_from_euler(0, math.pi / 2, 0),
         "rgba": [0.05, 0.25, 0.55, 1]},
        {"g": "box", "size": [0.003, 0.003, 0.003], "pos": [0.0215, 0.025, CAM_Z], "orn": up, "rgba": [0.2, 0.9, 0.3, 1]},
    ]
    axle = quat_from_euler(math.pi / 2, 0, 0)
    tyre = [0.07, 0.07, 0.075, 1]
    core, rim = WHEEL_R - 0.003, WHEEL_R - 0.016     # shallow 3 mm tread pattern, not big lugs
    for x in (WHEEL_X, -WHEEL_X):
        for y in (WHEEL_Y, -WHEEL_Y):
            side = 1 if y > 0 else -1
            wh = [x, y, WHEEL_R]                 # spins in the 3D view (scene_loader.js)
            face = y + side * WHEEL_W / 2
            s.append({"g": "cyl", "r": 0.006, "l": WHEEL_Y - 0.04, "pos": [x, side * (WHEEL_Y + 0.04) / 2, 0],
                      "orn": axle, "rgba": black})
            s.append({"g": "cyl", "r": core, "l": WHEEL_W, "pos": [x, y, 0], "orn": axle, "rgba": tyre, "wheel": wh})
            # sidewall bulge: the tyre is rounder than a plain cylinder
            s.append({"g": "cyl", "r": WHEEL_R - 0.004, "l": WHEEL_W - 0.012, "pos": [x, y, 0], "orn": axle,
                      "rgba": tyre, "wheel": wh})
            s.append({"g": "cyl", "r": rim, "l": 0.002, "pos": [x, face + side * 0.0005, 0], "orn": axle,
                      "rgba": [0.10, 0.10, 0.11, 1], "wheel": wh})
            s.append({"g": "cyl", "r": rim + 0.002, "l": 0.0015, "pos": [x, face, 0], "orn": axle,
                      "rgba": [0.02, 0.02, 0.02, 1], "wheel": wh})
            s.append({"g": "cyl", "r": 0.006, "l": 0.004, "pos": [x, face + side * 0.002, 0], "orn": axle,
                      "rgba": black, "wheel": wh})
            for j in range(3):                   # three silver spokes from the hub to the rim
                th = 2 * math.pi * j / 3 + math.pi / 2
                r0, r1 = 0.006, rim * 0.9
                r = (r0 + r1) / 2
                s.append({"g": "box", "size": [0.005, 0.002, r1 - r0], "orn": quat_from_euler(0, math.pi / 2 - th, 0),
                          "pos": [x + r * math.cos(th), face + side * 0.0018, r * math.sin(th)],
                          "rgba": silver, "wheel": wh})
            for j in range(30):                  # fine tread pattern: two staggered rows of small blocks
                th = 2 * math.pi * j / 30
                r = (core + WHEEL_R) / 2
                for half in (-1, 1):
                    off = 0.004 if (j % 2) == (half > 0) else 0
                    s.append({"g": "box", "size": [0.005, WHEEL_W / 2 - 0.004, WHEEL_R - core],
                              "pos": [x + r * math.cos(th), y + half * (WHEEL_W / 4 + off / 2), r * math.sin(th)],
                              "orn": quat_from_euler(0, math.pi / 2 - th, 0), "rgba": tyre, "wheel": wh})
    return s
