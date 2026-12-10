"""
The map every robot gets at the start of a run, in standard formats.

Before the first step the arena hands each brain the map of the scene (everything solid
between 8 and 45 cm above the floor), plus the robot's pose
in that map on every step (obs.pose = (x, y, yaw)). Turning it into an LLM-friendly form is
up to the participant.

Files (in info["map_dir"], also sent to remote brains in info["map"]):

  map.pgm + map.yaml   occupancy grid in the ROS map_server format
                       pixel 0 = occupied, 254 = free, 205 = unknown (outside / unreachable);
                       first image row = the NORTH edge (max y), like any ROS map
  map.png              the same image as PNG
  map_points.npy/.csv  2D point cloud: x, y (metres) of obstacle surface points facing the
                       free space

Frame: world metres, x east, y north, yaw 0 = +x, counter-clockwise positive (radians).
The yaml "origin" is the world (x, y, yaw) of the lower-left pixel, as in ROS.
"""
from __future__ import annotations

import base64
import io
import json
import math
import os
from collections import deque
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np

OCC, FREE, UNKNOWN = 0, 254, 205
ROBOT_RADIUS = 0.22


@dataclass
class RawMap:
    occ: np.ndarray          # bool [j, i], j = 0 is the SOUTH row (y = origin_y)
    known: np.ndarray        # bool [j, i], False = unknown (free space the robot cannot reach)
    res: float
    origin: Tuple[float, float]

    @staticmethod
    def load(folder: str) -> "RawMap":
        """Rebuild from a saved map folder (map.png + map.yaml): occupied = 0, unknown = 205."""
        img, meta, _ = load_map(folder)
        img = img[::-1]
        occ = img == OCC
        return RawMap(occ, img != UNKNOWN, float(meta["resolution"]), (float(meta["origin"][0]), float(meta["origin"][1])))

    # ------------------------------------------------------------ build
    @staticmethod
    def from_world(world, scene_info, res: float = 0.05) -> "RawMap":
        """Everything solid between 8 and 45 cm above the floor, over the scene bounds plus a margin so the outer walls are whole."""
        x0, y0, x1, y1 = scene_info.bounds
        pad = 0.4
        g = world.grid((x0 - pad, y0 - pad, x1 + pad, y1 + pad), res, max(0.08, world.floor_cut), 0.45)
        occ = g.occ.copy()
        m = RawMap(occ, np.ones_like(occ), res, g.origin)
        # unknown = free cells not connected to any spawn point (outside the walls, closed pits)
        reach = np.zeros_like(occ)
        for sp in scene_info.spawn_points.values():
            i, j = m.cell(sp.x, sp.y)
            if not occ[j, i] and not reach[j, i]:
                _flood(occ, reach, (i, j))
        m.known = occ | reach
        return m

    def line_of_sight(self, a, b) -> bool:
        """True if no solid map pixel lies between points a and b (x, y)."""
        n = max(2, int(math.hypot(b[0] - a[0], b[1] - a[1]) / (self.res * 0.5)) + 1)
        t = np.linspace(0.0, 1.0, n)
        xs, ys = a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t
        h, w = self.occ.shape
        i = np.clip(((xs - self.origin[0]) / self.res).astype(int), 0, w - 1)
        j = np.clip(((ys - self.origin[1]) / self.res).astype(int), 0, h - 1)
        return not self.occ[j, i].any()

    def cell(self, x: float, y: float) -> Tuple[int, int]:
        h, w = self.occ.shape
        return (min(w - 1, max(0, int((x - self.origin[0]) / self.res))),
                min(h - 1, max(0, int((y - self.origin[1]) / self.res))))

    def xy(self, i: int, j: int) -> Tuple[float, float]:
        return self.origin[0] + (i + 0.5) * self.res, self.origin[1] + (j + 0.5) * self.res

    def image(self) -> np.ndarray:
        """uint8 ROS map image, row 0 = north."""
        img = np.where(self.occ, OCC, np.where(self.known, FREE, UNKNOWN)).astype(np.uint8)
        return img[::-1]

    def points(self) -> np.ndarray:
        """Obstacle cells that touch reachable free space: the surfaces seen from the free space."""
        free = self.known & ~self.occ
        touch = np.zeros_like(free)
        touch[1:, :] |= free[:-1, :]
        touch[:-1, :] |= free[1:, :]
        touch[:, 1:] |= free[:, :-1]
        touch[:, :-1] |= free[:, 1:]
        j, i = np.nonzero(self.occ & touch)
        return np.stack([self.origin[0] + (i + 0.5) * self.res,
                         self.origin[1] + (j + 0.5) * self.res], axis=1).round(3)

    def yaml_dict(self) -> dict:
        return {"image": "map.pgm", "resolution": self.res,
                "origin": [round(self.origin[0], 4), round(self.origin[1], 4), 0.0],
                "negate": 0, "occupied_thresh": 0.65, "free_thresh": 0.196,
                "width": int(self.occ.shape[1]), "height": int(self.occ.shape[0]),
                "frame": "x east, y north, yaw 0 = +x, counter-clockwise, metres / radians"}

    def save(self, folder: str) -> str:
        from PIL import Image
        os.makedirs(folder, exist_ok=True)
        img = self.image()
        h, w = img.shape
        with open(os.path.join(folder, "map.pgm"), "wb") as f:
            f.write(f"P5\n{w} {h}\n255\n".encode("ascii"))
            f.write(img.tobytes())
        Image.fromarray(img).save(os.path.join(folder, "map.png"))
        with open(os.path.join(folder, "map.yaml"), "w", encoding="utf-8") as f:
            for k, v in self.yaml_dict().items():
                f.write(f"{k}: {json.dumps(v)}\n")
        pts = self.points()
        np.save(os.path.join(folder, "map_points.npy"), pts.astype(np.float32))
        np.savetxt(os.path.join(folder, "map_points.csv"), pts, fmt="%.3f", delimiter=",", header="x,y", comments="")
        return folder

    def to_info(self) -> dict:
        """Everything a remote brain needs to rebuild the files (sent once in reset.info)."""
        from PIL import Image
        buf = io.BytesIO()
        Image.fromarray(self.image()).save(buf, format="PNG")
        return {"yaml": self.yaml_dict(), "png_b64": base64.b64encode(buf.getvalue()).decode("ascii"),
                "points": self.points().tolist()}


def _flood(occ, reach, s):
    h, w = occ.shape
    q = deque([s])
    reach[s[1], s[0]] = True
    while q:
        i, j = q.popleft()
        for a, b in ((i + 1, j), (i - 1, j), (i, j + 1), (i, j - 1)):
            if 0 <= a < w and 0 <= b < h and not occ[b, a] and not reach[b, a]:
                reach[b, a] = True
                q.append((a, b))


# ---------------------------------------------------------------- participant side
def write_from_info(folder: str, info_map: dict) -> str:
    """Remote client: rebuild map.pgm / map.png / map.yaml / map_points.* from reset.info."""
    from PIL import Image
    os.makedirs(folder, exist_ok=True)
    img = np.asarray(Image.open(io.BytesIO(base64.b64decode(info_map["png_b64"]))).convert("L"))
    h, w = img.shape
    with open(os.path.join(folder, "map.pgm"), "wb") as f:
        f.write(f"P5\n{w} {h}\n255\n".encode("ascii"))
        f.write(img.astype(np.uint8).tobytes())
    Image.fromarray(img).save(os.path.join(folder, "map.png"))
    with open(os.path.join(folder, "map.yaml"), "w", encoding="utf-8") as f:
        for k, v in info_map["yaml"].items():
            f.write(f"{k}: {json.dumps(v)}\n")
    pts = np.asarray(info_map.get("points", []), dtype=np.float32).reshape(-1, 2)
    np.save(os.path.join(folder, "map_points.npy"), pts)
    np.savetxt(os.path.join(folder, "map_points.csv"), pts, fmt="%.3f", delimiter=",", header="x,y", comments="")
    return folder


def load_map(folder: str):
    """-> (image uint8 [row 0 = north], meta dict from map.yaml, points Nx2). No ROS needed."""
    from PIL import Image
    meta = {}
    with open(os.path.join(folder, "map.yaml"), encoding="utf-8") as f:
        for line in f:
            if ":" in line:
                k, v = line.split(":", 1)
                try:
                    meta[k.strip()] = json.loads(v.strip())
                except ValueError:
                    meta[k.strip()] = v.strip()
    img = np.asarray(Image.open(os.path.join(folder, "map.png")).convert("L"))
    pts = np.load(os.path.join(folder, "map_points.npy"))
    return img, meta, pts
