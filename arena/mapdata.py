"""
The map every robot gets at the start of a run, in standard formats.

Before the first step the arena hands each brain the map of the scene (everything solid
between 8 and 45 cm above the floor), plus the robot's pose
in that map on every step (obs.pose = (x, y, yaw)). Turning it into an LLM-friendly form is
up to the participant (see to_ascii below for a small example).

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

    def seen_cells(self, x: float, y: float, yaw: float, hfov_deg: float, max_range: float = 6.0,
                   cell: float = 0.25) -> List[Tuple[float, float]]:
        """Centres of the cell x cell squares the camera can see from (x, y, yaw): rays across the
        horizontal field of view, each stopping at the first occupied map pixel (walls hide what
        is behind them). The hit wall pixel counts as seen."""
        h, w = self.occ.shape
        half = math.radians(hfov_deg) / 2
        n_rays = max(2, int(hfov_deg) + 1)
        step = self.res * 0.5
        dists = np.arange(step, max_range, step)
        out = set()
        for a in np.linspace(yaw - half, yaw + half, n_rays):
            xs, ys = x + dists * math.cos(a), y + dists * math.sin(a)
            i = ((xs - self.origin[0]) / self.res).astype(int)
            j = ((ys - self.origin[1]) / self.res).astype(int)
            inside = (i >= 0) & (i < w) & (j >= 0) & (j < h)
            stop = len(dists) if inside.all() else int(np.argmin(inside))
            hit = np.nonzero(self.occ[j[:stop], i[:stop]])[0]
            if len(hit):
                stop = hit[0] + 1
            for px, py in zip(xs[:stop], ys[:stop]):
                out.add((int(math.floor(px / cell)), int(math.floor(py / cell))))
        return [(round((ci + 0.5) * cell, 3), round((cj + 0.5) * cell, 3)) for ci, cj in out]

    # ------------------------------------------------------------ formats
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


def layer(img: np.ndarray, meta: dict, points, radius: float) -> np.ndarray:
    """0/1 uint8 layer on the map grid (same shape and rows as the map image, row 0 = north):
    1 where a pixel is within ``radius`` metres of any point. Use it for obs.visited
    (radius ~0.22, the robot body) or obs.seen (radius 0.125, half a seen square)."""
    res = meta["resolution"]
    ox, oy = meta["origin"][0], meta["origin"][1]
    h, w = img.shape
    out = np.zeros((h, w), np.uint8)
    r = max(0, int(math.ceil(radius / res)))
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    disk = (xx * xx + yy * yy) * res * res <= radius * radius + 1e-9
    for x, y in points:
        c = int((x - ox) / res)
        row = h - 1 - int((y - oy) / res)
        r0, r1, c0, c1 = row - r, row + r + 1, c - r, c + r + 1
        if r1 <= 0 or c1 <= 0 or r0 >= h or c0 >= w:
            continue
        sub = disk[max(0, -r0):disk.shape[0] - max(0, r1 - h), max(0, -c0):disk.shape[1] - max(0, c1 - w)]
        out[max(0, r0):min(h, r1), max(0, c0):min(w, c1)] |= sub.astype(np.uint8)
    return out


ARROWS = ">^<v"   # robot heading in to_ascii: east, north, west, south


def to_ascii(img: np.ndarray, meta: dict, cell: float = 0.5, pose: Optional[Sequence[float]] = None,
             visited=None, seen=None, fov_deg: Optional[float] = None, fov_range: float = 3.0) -> str:
    """Example converter: ROS map -> spreadsheet-style grid (columns A.., rows 1.., north up).

    '#' wall/furniture (at least 25% of the cell occupied), '?' mostly unknown, '.' free,
    'o' the robot has driven here (visited), ',' a photo has shown this cell (seen) but the robot
    was not there, '*' inside the camera's field of view right now (fov_deg, up to fov_range m,
    walls stop it), robot = one of > ^ < v (its heading)."""
    res = meta["resolution"]
    k = max(1, int(round(cell / res)))
    h, w = img.shape
    rows, cols = (h + k - 1) // k, (w + k - 1) // k
    ox, oy = meta["origin"][0], meta["origin"][1]

    def col(i):
        s, i = "", i + 1
        while i:
            i, r = divmod(i - 1, 26)
            s = chr(65 + r) + s
        return s

    def cell_of(x, y):
        return int((x - ox) / res) // k, (h - 1 - int((y - oy) / res)) // k

    def coarse(lay):
        pad = np.zeros((rows * k, cols * k), np.uint8)
        pad[:h, :w] = lay
        return pad.reshape(rows, k, cols, k).max(axis=(1, 3)).astype(bool)

    vis = coarse(layer(img, meta, visited, 0.15)) if visited else np.zeros((rows, cols), bool)
    sn = coarse(layer(img, meta, seen, 0.12)) if seen else np.zeros((rows, cols), bool)
    fov = np.zeros((rows, cols), bool)
    rob, arrow = None, "R"
    if pose is not None:
        rob = cell_of(pose[0], pose[1])
        arrow = ARROWS[int(round(math.degrees(pose[2]) / 90.0)) % 4]
        if fov_deg:
            occ = img == OCC
            half = math.radians(fov_deg) / 2
            for a in np.linspace(pose[2] - half, pose[2] + half, max(3, int(fov_deg / 3))):
                for d in np.arange(res, fov_range, res):
                    x, y = pose[0] + d * math.cos(a), pose[1] + d * math.sin(a)
                    pc, pr = int((x - ox) / res), h - 1 - int((y - oy) / res)
                    if not (0 <= pc < w and 0 <= pr < h) or occ[pr, pc]:
                        break
                    fov[pr // k, pc // k] = True
    names = [col(i) for i in range(cols)]
    cw = max(len(n) for n in names) + 1
    rw = len(str(rows))
    head = " " * (rw + 1) + "".join(n.ljust(cw) for n in names)
    out = [head.rstrip()]
    for r in range(rows):
        line = []
        for c in range(cols):
            blk = img[r * k:(r + 1) * k, c * k:(c + 1) * k]
            if rob == (c, r):
                ch = arrow
            elif (blk == OCC).mean() >= 0.25:
                ch = "#"
            elif (blk == UNKNOWN).mean() > 0.5:
                ch = "?"
            elif fov[r, c]:
                ch = "*"
            elif vis[r, c]:
                ch = "o"
            elif sn[r, c]:
                ch = ","
            else:
                ch = "."
            line.append(ch.ljust(cw))
        out.append(f"{r + 1:>{rw}} " + "".join(line) + str(r + 1))
    out.append(head.rstrip())
    return "\n".join(out)


def render_map(img: np.ndarray, meta: dict, pose=None, visited=None, seen=None,
               fov_deg: Optional[float] = None, fov_range: float = 3.0, scale: int = 4) -> np.ndarray:
    """Example converter: the map as an RGB picture for a VLM. Grey walls, white floor, light blue =
    seen by a photo, orange = driven, yellow wedge = camera view now, red arrow = robot."""
    from PIL import Image, ImageDraw
    res = meta["resolution"]
    ox, oy = meta["origin"][0], meta["origin"][1]
    h, w = img.shape
    rgb = np.full((h, w, 3), 255, np.uint8)
    rgb[img == UNKNOWN] = (200, 200, 200)
    if seen:
        rgb[layer(img, meta, seen, 0.125).astype(bool) & (img == FREE)] = (200, 225, 255)
    if visited:
        rgb[layer(img, meta, visited, 0.2).astype(bool) & (img == FREE)] = (255, 200, 140)
    rgb[img == OCC] = (60, 60, 60)
    im = Image.fromarray(rgb).resize((w * scale, h * scale), Image.NEAREST)
    if pose is not None:
        d = ImageDraw.Draw(im)
        px = ((pose[0] - ox) / res) * scale
        py = (h - (pose[1] - oy) / res) * scale
        if fov_deg:
            r = fov_range / res * scale
            a0, a1 = -math.degrees(pose[2]) - fov_deg / 2, -math.degrees(pose[2]) + fov_deg / 2
            ov = Image.new("RGBA", im.size, (0, 0, 0, 0))
            ImageDraw.Draw(ov).pieslice([px - r, py - r, px + r, py + r], a0, a1, fill=(255, 220, 0, 90))
            im = Image.alpha_composite(im.convert("RGBA"), ov).convert("RGB")
            d = ImageDraw.Draw(im)
        L = 0.35 / res * scale
        c, s_ = math.cos(pose[2]), -math.sin(pose[2])
        tip = (px + c * L, py + s_ * L)
        left = (px - c * L * 0.5 - s_ * L * 0.5, py - s_ * L * 0.5 + c * L * 0.5)
        right = (px - c * L * 0.5 + s_ * L * 0.5, py - s_ * L * 0.5 - c * L * 0.5)
        d.polygon([tip, left, right], fill=(220, 30, 30))
    return np.asarray(im)
