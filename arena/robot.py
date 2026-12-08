"""
WheeledRobot: the single standard body every participant spawns.

It owns only "hardware": motors, a first-person camera, a bump sensor and a short front range
reading (``front_m``). It knows nothing about decision making; a brain talks to it only through
Observation / Action (see agent_api.py).

Motion is kinematic: the rover follows its command (ramped by the acceleration limits) exactly,
and a move that would push it deeper into a wall, furniture or another robot is refused (bump:
the rover stops there). Collisions are checked on the body's outline seen from above (chassis, camera, wheels) against the
scene's solid grid between the floor and the top of the rover (arena/world.py).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .agent_api import Action, Observation
from .world import BASE_Z, CAM_Z, FOOTPRINT, WHEEL_R, WHEEL_W, WHEEL_X, WHEEL_Y, Grid

FRONT_MAX = 5.0          # front_m when nothing is ahead (m)


@dataclass
class RobotSpec:
    wheel_radius: float = WHEEL_R
    wheel_separation: float = 2 * WHEEL_Y    # track width (left and right wheel pairs, skid steer)
    max_linear: float = 0.6          # m/s
    max_angular: float = 2.0         # rad/s
    max_linear_accel: float = 1.5    # m/s^2  (same for everyone, enforced by the body)
    max_angular_accel: float = 6.0   # rad/s^2
    # camera (pinhole, fixed in the chassis front, looking forward; cannot pan)
    cam_width: int = 320
    cam_height: int = 240
    cam_fov_deg: float = 75.0        # vertical field of view
    cam_offset: Tuple[float, float, float] = (0.024, 0.0, CAM_Z)  # from base origin: webcam on top of the lidar
                                                                  #  of the Jetson, ~11 cm above the floor
    cam_pitch_deg: float = 5.0       # slightly up: the camera sits low
    cam_near: float = 0.02
    cam_far: float = 20.0


# the body seen from above (robot frame, m): chassis, camera, the four wheels (see world.robot_shapes)
_PARTS = [(-0.094, 0.094, -0.069, 0.069)] +          [(x - WHEEL_R, x + WHEEL_R, y - WHEEL_W / 2, y + WHEEL_W / 2)
                                                  for x in (WHEEL_X, -WHEEL_X) for y in (WHEEL_Y, -WHEEL_Y)]


def _footprint_points(step: float = 0.02) -> np.ndarray:
    pts = []
    for x0, x1, y0, y1 in _PARTS:
        nx, ny = max(2, int(round((x1 - x0) / step)) + 1), max(2, int(round((y1 - y0) / step)) + 1)
        gx, gy = np.meshgrid(np.linspace(x0, x1, nx), np.linspace(y0, y1, ny))
        pts.append(np.stack([gx.ravel(), gy.ravel()], axis=1))
    return np.unique(np.round(np.concatenate(pts), 4), axis=0)


_PTS = _footprint_points()


class WheeledRobot:
    def __init__(self, body: int, name: str, position: Sequence[float], yaw: float,
                 spec: Optional[RobotSpec] = None, grid: Optional[Grid] = None,
                 others: Callable[[], List["WheeledRobot"]] = lambda: [],
                 render: Optional[Callable[["WheeledRobot"], Tuple[np.ndarray, np.ndarray]]] = None):
        """body: the robot's id in the World. grid: the scene's solids at rover height.
        others: the other robots (for bumping into them). render: draws this robot's camera."""
        self.body = body
        self.name = name
        self.spec = spec or RobotSpec()
        self.grid = grid
        self.others = others
        self.render = render
        self.frame_cache = None    # (rgb, metric depth) rendered for this tick by the engine
        self._cmd = (0.0, 0.0)
        self._target = (0.0, 0.0)
        self._pose = (float(position[0]), float(position[1]), float(yaw))
        self._prev = self._pose
        self._vel = (0.0, 0.0)
        self._hits: set = set()
        self._depth: Dict[int, int] = self._contacts(self._pose)

    # ------------------------------------------------------------------ motion
    def set_velocity(self, linear: float, angular: float) -> None:
        """Differential drive command (m/s, rad/s), clamped to the robot limits.
        The motion ramps toward it with the robot's acceleration limits."""
        s = self.spec
        linear = float(np.clip(linear, -s.max_linear, s.max_linear))
        angular = float(np.clip(angular, -s.max_angular, s.max_angular))
        self._target = (linear, angular)

    def propose(self, dt: float) -> None:
        """Ramp the command and move to where the rover would be after dt. The engine moves every
        robot first, then calls resolve() on each."""
        s = self.spec
        (v, w), (tv, tw) = self._cmd, self._target
        dv, dw = s.max_linear_accel * dt, s.max_angular_accel * dt
        v += min(max(tv - v, -dv), dv)
        w += min(max(tw - w, -dw), dw)
        self._cmd = (v, w)
        x, y, yaw = self._prev = self._pose
        mid = yaw + w * dt / 2.0                       # exact enough for an arc over one step
        self._pose = (x + v * dt * math.cos(mid), y + v * dt * math.sin(mid),
                      math.atan2(math.sin(yaw + w * dt), math.cos(yaw + w * dt)))
        self._vel = (v, w)

    def resolve(self) -> None:
        """Refuse the proposed move if it pushes the rover deeper into anything."""
        depth = self._contacts(self._pose)
        # backing out of an overlap that already existed (spawned touching a wall, another robot
        # drove into us) is allowed; only a move that makes some overlap bigger is refused
        old = self._depth
        moved = self._pose != self._prev
        hits = {b for b, n in depth.items() if n > old.get(b, 0)} if moved else set()
        self._hits = hits or set(depth)
        if hits:                                       # blocked: stay, and stop like a bumper would
            self._pose = self._prev
            self._vel = (0.0, 0.0)
            self._cmd = (0.0, 0.0)
        else:
            self._depth = depth

    def _world_points(self, pose) -> Tuple[np.ndarray, np.ndarray]:
        x, y, yaw = pose
        c, s = math.cos(yaw), math.sin(yaw)
        return x + c * _PTS[:, 0] - s * _PTS[:, 1], y + s * _PTS[:, 0] + c * _PTS[:, 1]

    def _contacts(self, pose) -> Dict[int, int]:
        """Footprint points inside something, per body (a measure of how deep the overlap is)."""
        px, py = self._world_points(pose)
        out: Dict[int, int] = {}
        if self.grid is not None:
            ids = self.grid.lookup(px, py)
            b, n = np.unique(ids[ids >= 0], return_counts=True)
            out.update(zip(b.tolist(), n.tolist()))
        for o in self.others():
            k = int(o.inside(px, py).sum())
            if k:
                out[o.body] = k
        return out

    def inside(self, px: np.ndarray, py: np.ndarray) -> np.ndarray:
        """Which world points lie inside this rover's footprint."""
        x, y, yaw = self._pose
        c, s = math.cos(yaw), math.sin(yaw)
        dx, dy = px - x, py - y
        lx, ly = c * dx + s * dy, -s * dx + c * dy
        x0, x1, y0, y1 = FOOTPRINT
        return (lx >= x0) & (lx <= x1) & (ly >= y0) & (ly <= y1)

    def stop(self) -> None:
        self.set_velocity(0.0, 0.0)

    def apply(self, action: Action) -> None:
        self.set_velocity(action.linear, action.angular)

    # ----------------------------------------------------------------- sensing
    def get_pose(self) -> Tuple[float, float, float]:
        return self._pose

    def get_velocity(self) -> Tuple[float, float]:
        return self._vel

    def body_pose(self):
        """Position and quaternion of the body (for the 3D scene)."""
        x, y, yaw = self._pose
        return [x, y, BASE_Z], [0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2)]

    def camera_eye_target(self):
        """Eye, target and up vector (world, z up) of the fixed front camera at the current pose."""
        s = self.spec
        x, y, yaw = self._pose
        c, sn = math.cos(yaw), math.sin(yaw)
        rot = np.array([[c, -sn, 0.0], [sn, c, 0.0], [0.0, 0.0, 1.0]])
        eye = np.array([x, y, BASE_Z]) + rot @ np.array(s.cam_offset)
        pitch = math.radians(s.cam_pitch_deg)
        fwd = rot @ np.array([math.cos(pitch), 0.0, math.sin(pitch)])
        return eye, eye + fwd, np.array([0.0, 0.0, 1.0])

    def view_matrix(self) -> List[float]:
        """OpenGL view matrix of the camera, column-major (16 numbers)."""
        eye, target, up = self.camera_eye_target()
        f = target - eye
        f /= np.linalg.norm(f)
        r = np.cross(f, up)
        r /= np.linalg.norm(r)
        u = np.cross(r, f)
        m = np.eye(4)
        m[0, :3], m[1, :3], m[2, :3] = r, u, -f
        m[:3, 3] = -m[:3, :3] @ eye
        return m.T.ravel().tolist()

    def get_camera_image(self) -> Tuple[np.ndarray, np.ndarray]:
        """First-person RGB (HxWx3 uint8) and metric depth (HxW float32)."""
        if self.frame_cache is not None:
            frame, self.frame_cache = self.frame_cache, None
            return frame
        if self.render is None:
            raise RuntimeError("no camera renderer")
        return self.render(self)

    def front_distance(self) -> float:
        """Free distance straight ahead, from the front bumper (m, capped at FRONT_MAX): three lines
        (left edge, centre, right edge of the chassis) over the solid grid and the other robots."""
        x, y, yaw = self._pose
        c, s = math.cos(yaw), math.sin(yaw)
        d = np.arange(0.0, FRONT_MAX, 0.02)
        best = FRONT_MAX
        others = self.others()
        for lat in (-0.15, 0.0, 0.15):
            px = x + c * (FOOTPRINT[1] + d) - s * lat
            py = y + s * (FOOTPRINT[1] + d) + c * lat
            hit = self.grid.lookup(px, py) >= 0 if self.grid is not None else np.zeros(len(d), bool)
            for o in others:
                hit |= o.inside(px, py)
            if hit.any():
                best = min(best, float(d[int(np.argmax(hit))]))
        return round(best, 2)

    def is_colliding(self, also_ignore=()) -> bool:
        """Bump sensor: the last move pushed into something (other robots count)."""
        return any(b not in also_ignore for b in self._hits)

    def observe(self, step: int, sim_time: float, task: str = "", camera: bool = True) -> Observation:
        """Sensor snapshot for the brain: camera (if asked) + bump."""
        rgb, depth = self.get_camera_image() if camera else (None, None)
        return Observation(step=step, time=sim_time, rgb=rgb, depth=depth, collided=self.is_colliding(),
                           task=task)

    @property
    def command(self) -> Tuple[float, float]:
        return self._cmd
