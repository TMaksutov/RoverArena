"""
MeshScene: use your own 3D scan of a room instead of the built-in office.

Put the scan (an uncompressed .glb, or .obj + .mtl + texture) somewhere like
assets/scans/my_room/ and point a scene config at it, e.g.:

    "scene": {
        "type": "mesh",
        "visual": "assets/scans/my_room/room.glb",
        "collision": "assets/scans/my_room/room.glb",   # optional, defaults to visual
        "scale": 1.0,
        "y_up": true,                                    # glTF and most scanners are Y-up
        "position": [0, 0, 0],                           # lift / lower so the scan floor is at z = 0
        "yaw_deg": 0,
        "tilt_deg": [0, 0],                              # optional roll / pitch to level a tilted scan floor
        "spawn_points": {"start_a": [0.5, 0.0, 0], "start_b": [-1.0, 1.0, 90]},
        "floor_visible": true,                           # false: cameras see the scan's own floor
        "collision_floor_cut": 0.06                      # scan surfaces below this height are floor:
    }                                                    #  robots drive over them (bumpy scanned floors)

The converter (tools/world_to_mjcf.py) draws the file's meshes and reads its triangles for bumps
and the map (arena/scenes/meshfile.py). Ready-made examples: assets/scans/*/map.json (see assets/scans/README.md).
"""
from __future__ import annotations

import math
import os
from typing import Dict, Optional, Sequence

import numpy as np

from ..world import World, quat_from_euler, quat_matrix, url
from .base import Scene, SceneInfo, SpawnPoint, add_ground_plane, overview
from .meshfile import load_triangles

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _resolve(path: str) -> str:
    return path if os.path.isabs(path) else os.path.join(ROOT, path)


def _qmul(a: Sequence[float], b: Sequence[float]) -> list:
    """Quaternion product a*b ([x, y, z, w]): rotate by b, then by a."""
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return [aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz]


class MeshScene(Scene):
    name = "mesh"

    def __init__(self, visual: str, collision: Optional[str] = None, scale: float = 1.0,
                 y_up: bool = True, position: Sequence[float] = (0, 0, 0), yaw_deg: float = 0.0,
                 spawn_points: Optional[Dict[str, Sequence[float]]] = None, add_floor: bool = True,
                 bounds: Optional[Sequence[float]] = None, floor_visible: bool = True,
                 name: Optional[str] = None, collision_floor_cut: Optional[float] = None,
                 tilt_deg: Optional[Sequence[float]] = None, rooms: Optional[dict] = None,
                 drop_meshes: Optional[Sequence[str]] = None, **_):
        self.visual = _resolve(visual)
        self.collision = _resolve(collision) if collision else self.visual
        if not url(self.visual):
            raise ValueError(f"{visual}: the scan must be inside the project folder (the cameras load it from there)")
        self.scale = float(scale)
        self.orn = quat_from_euler(math.pi / 2 if y_up else 0.0, 0.0, math.radians(yaw_deg))
        if tilt_deg:  # level a scan whose floor is slightly tilted: extra roll / pitch about the world x / y axes
            self.orn = _qmul(quat_from_euler(math.radians(tilt_deg[0]), math.radians(tilt_deg[1]), 0.0), self.orn)
        self.floor_visible = add_floor and floor_visible
        self.display_name = name
        self.position = [float(v) for v in position]
        self.spawn = spawn_points or {"start": [0, 0, 0]}
        self.bounds = tuple(bounds) if bounds else (-10, -10, 10, 10)
        self.floor_cut = float(collision_floor_cut or 0.0)
        self.drop_meshes = list(drop_meshes or [])   # glTF mesh names left out of the visuals
        self.rooms = dict(rooms or {})       # name -> [x0, y0, x1, y1] or a list of such boxes

    def build(self, world: World) -> SceneInfo:
        if self.floor_visible:
            add_ground_plane(world)
        V, F = load_triangles(self.collision)
        V = V * self.scale
        # keep only what can matter (the robot band is under half a metre): far fewer triangles to cut
        z = V @ quat_matrix(self.orn)[2] + self.position[2]
        keep = z[F].min(axis=1) <= 0.6
        F = F[keep]
        world.floor_cut = max(world.floor_cut, self.floor_cut)
        world.add([{"g": "file", "url": url(self.visual), "scale": [self.scale] * 3, "pos": [0, 0, 0],
                    "orn": [0, 0, 0, 1], "rgba": [1, 1, 1, 1], "drop": self.drop_meshes}],
                  [{"g": "tris", "V": V.astype(np.float32), "F": F}], pos=self.position, orn=self.orn)
        spawn = {k: SpawnPoint(v[0], v[1], math.radians(v[2] if len(v) > 2 else 0.0))
                 for k, v in self.spawn.items()}
        return SceneInfo(name=self.display_name or os.path.basename(self.visual), spawn_points=spawn,
                         bounds=self.bounds, overview_camera=overview(self.bounds), rooms=self.rooms)
