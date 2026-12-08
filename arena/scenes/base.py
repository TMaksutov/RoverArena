"""Scene interface + small geometry helpers shared by scenes. Everything builds into a World."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from ..world import World, quat_yaw, url


@dataclass
class SpawnPoint:
    x: float
    y: float
    yaw: float = 0.0


@dataclass
class SceneObject:
    """Ground-truth object kept by the simulator (for tasks and scoring, never sent to brains)."""
    name: str
    kind: str
    x: float
    y: float
    z: float = 0.0
    room: str = ""
    body: int = -1


@dataclass
class SceneInfo:
    name: str
    spawn_points: Dict[str, SpawnPoint]
    bounds: Tuple[float, float, float, float]          # xmin, ymin, xmax, ymax
    objects: List[SceneObject] = field(default_factory=list)
    rooms: Dict[str, Tuple[float, float, float, float]] = field(default_factory=dict)
    overview_camera: Tuple[float, float, float, Sequence[float]] = (16.0, 0.0, -60.0, (0, 0, 0))


class Scene:
    """A scene builds its objects into a World and describes it."""

    name = "scene"

    def build(self, world: World) -> SceneInfo:  # pragma: no cover - abstract
        raise NotImplementedError


# ---------------------------------------------------------------- geometry
def add_ground_plane(world: World, rgba=(0.55, 0.57, 0.55, 1)) -> int:
    """Grey ground for the cameras. Robots drive at z = 0 anyway: the floor has no collider."""
    return world.add([{"g": "box", "size": [120, 120, 0.002], "pos": [0, 0, -0.002], "orn": [0, 0, 0, 1],
                       "rgba": list(rgba)}])


def _quads(quads) -> dict:
    v, uv, n, idx = [], [], [], []
    for corners, normal, uv4 in quads:
        base = len(v) // 3
        for c, t in zip(corners, uv4):
            v += c
            uv += t
            n += normal
        idx += [base, base + 1, base + 2, base, base + 2, base + 3]
    return {"g": "mesh", "v": v, "i": idx, "uv": uv, "n": n}


def textured_box(world: World, center, half, texture: Optional[str], collide: bool = True,
                 v_range=(0.0, 1.0), rgba=(1, 1, 1, 1)) -> int:
    """Axis-aligned static box whose side faces map the whole texture (u along length,
    v along height, v = 0 at the bottom). Top/bottom faces sample one texel so stripes don't leak on top."""
    hx, hy, hz = half
    v0, v1 = v_range
    side = [[0, v0], [1, v0], [1, v1], [0, v1]]
    top = [[0.5, 0.5]] * 4
    # each quad listed counter-clockwise as seen from outside
    mesh = _quads([
        ([[-hx, -hy, -hz], [hx, -hy, -hz], [hx, -hy, hz], [-hx, -hy, hz]], [0, -1, 0], side),   # -Y
        ([[hx, hy, -hz], [-hx, hy, -hz], [-hx, hy, hz], [hx, hy, hz]], [0, 1, 0], side),       # +Y
        ([[hx, -hy, -hz], [hx, hy, -hz], [hx, hy, hz], [hx, -hy, hz]], [1, 0, 0], side),       # +X
        ([[-hx, hy, -hz], [-hx, -hy, -hz], [-hx, -hy, hz], [-hx, hy, hz]], [-1, 0, 0], side),  # -X
        ([[-hx, -hy, hz], [hx, -hy, hz], [hx, hy, hz], [-hx, hy, hz]], [0, 0, 1], top),        # top
        ([[-hx, hy, -hz], [hx, hy, -hz], [hx, -hy, -hz], [-hx, -hy, -hz]], [0, 0, -1], top),   # bottom
    ])
    mesh.update(pos=[0, 0, 0], orn=[0, 0, 0, 1], rgba=list(rgba))
    if texture:
        mesh["tex"] = url(texture)
    col = [{"g": "box", "size": [2 * hx, 2 * hy, 2 * hz]}] if collide else []
    return world.add([mesh], col, pos=center)


def textured_quad(world: World, center, normal, width: float, height: float, texture: str,
                  horizontal: bool = False) -> int:
    """Flat textured panel (signs, floors, whiteboards). No collision.

    Vertical panel: ``normal`` points toward the reader; the image appears upright.
    Horizontal panel (floor): width along +X, height along +Y, facing up.
    """
    hw, hh = width / 2, height / 2
    if horizontal:
        corners = [[-hw, -hh, 0], [hw, -hh, 0], [hw, hh, 0], [-hw, hh, 0]]
        n = [0, 0, 1]
    else:
        nx, ny = normal[0], normal[1]
        rx, ry = -ny, nx                      # reader's right-hand direction
        corners = [[-rx * hw, -ry * hw, -hh], [rx * hw, ry * hw, -hh],
                   [rx * hw, ry * hw, hh], [-rx * hw, -ry * hw, hh]]
        n = [nx, ny, 0]
    mesh = _quads([(corners, n, [[0, 0], [1, 0], [1, 1], [0, 1]])])
    mesh.update(pos=[0, 0, 0], orn=[0, 0, 0, 1], rgba=[1, 1, 1, 1], tex=url(texture))
    return world.add([mesh], [], pos=center)


def compound(world: World, parts, position, yaw: float = 0.0, texture: Optional[str] = None) -> int:
    """Static object made of primitive parts, each with its own colour.

    part = (shape, size, local_xyz, rgba[, collide=True]); shape in box|cyl|sphere,
    size = half extents for box, (radius, length) for cyl, radius for sphere.
    The body sits at (x, y, 0) of ``position``, turned by ``yaw``.
    """
    shapes, cols = [], []
    for part in parts:
        shape, size, local, rgba = part[:4]
        collide = part[4] if len(part) > 4 else True
        if shape == "box":
            s = {"g": "box", "size": [2 * v for v in size]}
        elif shape == "cyl":
            s = {"g": "cyl", "r": size[0], "l": size[1]}
        elif shape == "sphere":
            s = {"g": "sphere", "r": size}
        else:
            raise ValueError(shape)
        s.update(pos=list(local), orn=[0, 0, 0, 1])
        if collide:
            cols.append(dict(s))
        s["rgba"] = list(rgba)
        if texture:
            s["tex"] = url(texture)
        shapes.append(s)
    return world.add(shapes, cols, pos=[position[0], position[1], 0.0], orn=quat_yaw(yaw))


def overview(bounds) -> Tuple[float, float, float, Sequence[float]]:
    xmin, ymin, xmax, ymax = bounds
    return (max(xmax - xmin, ymax - ymin) * 0.8, 0.0, -65.0, ((xmin + xmax) / 2, (ymin + ymax) / 2, 0))


__all__ = ["Scene", "SceneInfo", "SceneObject", "SpawnPoint", "add_ground_plane", "textured_box",
           "textured_quad", "compound", "overview"]
