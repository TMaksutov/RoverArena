"""
Optional helper for brains: Action(go_to=[x, y]) drives the robot to a point of the map.

A built-in A* planner works on the same occupancy map the brain received (arena/mapdata.py),
pooled to 0.1 m cells and grown by CLEARANCE (paths keep an extra SAFETY margin from walls where there
is room for it). Movable objects the rover sees are avoided too (Planner.set_seen), but never trap it:
if they close the only way, it plans as if they were not there. It follows the path and reports in
obs.nav: {"state": "driving" | "reached" | "blocked" | "idle", "target": [x, y],
"remaining_m": ..., "text": "..."}. Any non-zero linear / angular command drives by hand and
cancels go_to; go_to="stop" stops.
"""
from __future__ import annotations

import heapq
import math
from typing import List, Optional, Tuple

import numpy as np

from .mapdata import RawMap

SQ2 = math.sqrt(2.0)
CLEARANCE = 0.15    # the rover's collision box is 0.19 x 0.17 m: 0.13 m from its centre to a corner, + 2 cm
SAFETY = 0.15       # extra distance from walls and door frames when planning, m
NEAR = 2.0          # seen objects this close (m) are avoided even when others close the only way
SEEN_FOR = 15.0     # a movable object the rover saw stays an obstacle this long (s) after it was last seen
NEIGH = [(1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0),
         (1, 1, SQ2), (1, -1, SQ2), (-1, 1, SQ2), (-1, -1, SQ2)]


def _dilate(g: np.ndarray, n: int) -> np.ndarray:
    out = g.copy()
    for _ in range(n):
        d = out.copy()
        d[1:, :] |= out[:-1, :]
        d[:-1, :] |= out[1:, :]
        d[:, 1:] |= out[:, :-1]
        d[:, :-1] |= out[:, 1:]
        d[1:, 1:] |= out[:-1, :-1]
        d[:-1, :-1] |= out[1:, 1:]
        d[1:, :-1] |= out[:-1, 1:]
        d[:-1, 1:] |= out[1:, :-1]
        out = d
    return out


class Planner:
    """Planning grid shared by all robots of a run."""

    def __init__(self, raw: RawMap, res: float = 0.1, clearance: float = CLEARANCE):
        k = max(1, int(round(res / raw.res)))
        h, w = raw.occ.shape
        H, W = (h + k - 1) // k, (w + k - 1) // k
        pad = np.zeros((H * k, W * k), dtype=bool)
        pad[:h, :w] = raw.occ
        blocked = pad.reshape(H, k, W, k).any(axis=(1, 3))
        self.res, self.origin = raw.res * k, raw.origin
        self.n_tight = max(1, int(math.ceil(clearance / self.res)))
        self.n_safe = max(1, int(round(SAFETY / self.res)))
        self.tight0 = _dilate(blocked, self.n_tight)
        self.safe0 = _dilate(self.tight0, self.n_safe)
        self.tight, self.safe = self.tight0, self.safe0
        self.grid = self.tight
        self.h, self.w = self.grid.shape
        self.seen = {}                 # cell of a seen movable object -> time it was last seen
        self.dyn = np.zeros_like(self.tight0)
        self.version = 0               # changes when the seen obstacles change

    def set_seen(self, points, now: float) -> bool:
        """Movable objects the rover sees (scan hits [[x, y], ...]) block planning for SEEN_FOR seconds.
        True when the set of blocked cells changed."""
        for x, y in points:
            self.seen[self.cell(x, y)] = now
        old = len(self.seen)
        self.seen = {c: t for c, t in self.seen.items() if now - t < SEEN_FOR}
        cells = set(self.seen)
        if cells == getattr(self, "_cells", set()):
            return False
        self._cells = cells
        dyn = np.zeros_like(self.tight0)
        for i, j in cells:
            dyn[j, i] = True
        self.dyn = _dilate(dyn, self.n_tight) if cells else dyn
        self.tight = self.tight0 | self.dyn
        self.safe = self.safe0 | (_dilate(self.dyn, self.n_safe) if cells else self.dyn)
        self.grid = self.tight
        self.version += 1
        return True

    def path_blocked(self, pts) -> bool:
        """True if a planned path runs into a seen object."""
        return any(self.dyn[c[1], c[0]] for c in (self.cell(x, y) for x, y in pts))

    def cell(self, x, y):
        return (min(self.w - 1, max(0, int((x - self.origin[0]) / self.res))),
                min(self.h - 1, max(0, int((y - self.origin[1]) / self.res))))

    def xy(self, i, j):
        return self.origin[0] + (i + 0.5) * self.res, self.origin[1] + (j + 0.5) * self.res

    def nearest_free(self, s, max_r: int = 15):
        if not self.grid[s[1], s[0]]:
            return s
        best = None
        for r in range(1, max_r + 1):
            for di in range(-r, r + 1):
                for dj in (-r, r) if abs(di) != r else range(-r, r + 1):
                    a, b = s[0] + di, s[1] + dj
                    if 0 <= a < self.w and 0 <= b < self.h and not self.grid[b, a]:
                        d = di * di + dj * dj
                        if best is None or d < best[0]:
                            best = (d, (a, b))
            if best:
                return best[1]
        return None

    def astar(self, s, g):
        def h(c):
            dx, dy = abs(c[0] - g[0]), abs(c[1] - g[1])
            return max(dx, dy) + (SQ2 - 1) * min(dx, dy)
        openq = [(h(s), 0.0, s)]
        came, cost = {s: None}, {s: 0.0}
        grid = self.grid
        while openq:
            _, c, cur = heapq.heappop(openq)
            if cur == g:
                path = []
                while cur is not None:
                    path.append(cur)
                    cur = came[cur]
                return path[::-1]
            if c > cost[cur]:
                continue
            for di, dj, wgt in NEIGH:
                a, b = cur[0] + di, cur[1] + dj
                if not (0 <= a < self.w and 0 <= b < self.h) or grid[b, a]:
                    continue
                if di and dj and (grid[cur[1], a] or grid[b, cur[0]]):
                    continue
                nc = c + wgt
                if nc < cost.get((a, b), 1e18):
                    cost[(a, b)] = nc
                    came[(a, b)] = cur
                    heapq.heappush(openq, (nc + h((a, b)), nc, (a, b)))
        return None

    def line_free(self, p0, p1) -> bool:
        d = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
        for t in np.linspace(0, 1, max(2, int(d / (self.res * 0.5)))):
            i, j = self.cell(p0[0] + (p1[0] - p0[0]) * t, p0[1] + (p1[1] - p0[1]) * t)
            if self.grid[j, i]:
                return False
        return True

    def path(self, start_xy, goal_cell) -> Optional[List[Tuple[float, float]]]:
        """Plan on the safe grid (away from walls); fall back to the tight one in narrow places, and if seen
        objects close the only way, forget the far ones (they may have moved when the rover gets there), and only
        then the near ones too (the rover may then nudge one aside)."""
        near = np.zeros_like(self.tight0)
        for i, j in getattr(self, "_cells", ()):
            if math.dist(self.xy(i, j), start_xy) < NEAR:
                near[j, i] = True
        near = self.tight0 | _dilate(near, self.n_tight)
        for grid in (self.safe, self.tight, near, self.tight0):
            self.grid = grid
            s = self.nearest_free(self.cell(*start_xy), max_r=4 if grid is self.safe else 15)
            g = self.nearest_free(goal_cell, max_r=3 if grid is self.safe else 6)   # an object may sit on the goal
            cells = self.astar(s, g) if s is not None and g is not None else None
            if cells is not None:
                break
        else:
            self.grid = self.tight
            return None
        pts = [self.xy(*c) for c in cells]
        out, cur, idx = [], start_xy, 0
        while idx < len(pts) - 1:          # keep only the corners
            nxt = len(pts) - 1
            while nxt > idx + 1 and not self.line_free(cur, pts[nxt]):
                nxt -= 1
            out.append(pts[nxt])
            cur, idx = pts[nxt], nxt
        out = self._round_corners([tuple(start_xy)] + out)[1:] if out else out
        self.grid = self.tight
        return out or [pts[-1]]

    def _round_corners(self, pts, iters: int = 3, step: float = 0.1):
        """Smooth turns instead of sharp corners: Chaikin corner cutting (a cut is kept only where the
        shortcut stays in free space), then points every ~step m so the curve is followed closely."""
        for _ in range(iters):
            if len(pts) < 3:
                break
            new = [pts[0]]
            for i in range(1, len(pts) - 1):
                a, c, b = pts[i - 1], pts[i], pts[i + 1]
                p = (0.75 * c[0] + 0.25 * a[0], 0.75 * c[1] + 0.25 * a[1])
                q = (0.75 * c[0] + 0.25 * b[0], 0.75 * c[1] + 0.25 * b[1])
                if self.line_free(p, q):
                    new += [p, q]
                else:
                    new.append(c)
            new.append(pts[-1])
            pts = new
        dense = [pts[0]]
        for a, b in zip(pts, pts[1:]):
            n = max(1, int(math.hypot(b[0] - a[0], b[1] - a[1]) / step))
            dense += [(a[0] + (b[0] - a[0]) * k / n, a[1] + (b[1] - a[1]) * k / n) for k in range(1, n + 1)]
        return dense


class Navigator:
    """go_to, turn, move and cancel for one robot. planner=None: go_to is disabled, the rest works.

    States: idle, driving (go_to), turning, moving, reached (the last command finished), blocked."""

    def __init__(self, planner: Optional[Planner], max_linear: float, max_angular: float, speed: float = 0.45):
        self.pl = planner
        self.max_ang = max_angular
        self.speed = min(speed, max_linear)
        self.state, self.target, self.goal_xy = "idle", None, None
        self.path: List[Tuple[float, float]] = []
        self.text, self.remaining = "idle", None
        self._best, self._since, self._replans = 1e9, 0, 0
        self.turn_yaw, self.turn_deg = None, 0.0
        self.move_from, self.move_dist = None, 0.0
        self._halt = False          # send one zero command after cancel
        self._backup = 0            # ticks left of backing off after getting stuck
        self.cmd = None             # the command being carried out, e.g. "go_to [1.0, 2.0]"
        self.unreachable = []       # the last go_to, if it failed: a red dot on both maps until the next one

    def status(self) -> dict:
        return {"state": self.state, "target": self.target,
                "remaining_m": None if self.remaining is None else round(self.remaining, 2), "text": self.text}

    def cancel(self) -> None:
        """Manual linear/angular took over."""
        if self.state in ("driving", "turning", "moving"):
            self.state, self.path, self.text, self.cmd = "idle", [], "cancelled: driving by hand", None

    def stop(self) -> None:
        """Action(cancel=True): stop whatever runs (go_to, turn, move) and stand still."""
        if self.state in ("driving", "turning", "moving"):     # a finished drive keeps its "moved ..." text
            self.text = f"cancelled {self.cmd}" if self.cmd else "stopped"
        self.state, self.path, self.remaining, self.cmd = "idle", [], None, None
        self._halt = True

    def move(self, dist, pose) -> None:
        """Drive dist metres straight (negative = backwards) and stop. Cancels go_to / turn."""
        try:
            d = float(dist)
        except (TypeError, ValueError):
            self.state, self.text = "blocked", f"bad move {dist!r}: use metres, - = backwards"
            return
        self.move_from, self.move_dist, self.move_yaw = (pose[0], pose[1]), d, pose[2]
        self.state, self.path, self.target, self.remaining = "moving", [], None, abs(d)
        self.cmd, self.text = f"move {d:+.2f} m", f"moving {d:+.2f} m"
        self._best, self._since = 1e9, 0

    def turn(self, deg, pose) -> None:
        """Rotate in place by deg degrees (+ = left / counter-clockwise). Cancels go_to."""
        try:
            d = float(deg)
        except (TypeError, ValueError):
            self.state, self.text = "blocked", f"bad turn {deg!r}: use degrees, + = left"
            return
        self.turn_deg = d
        self.turn_yaw = pose[2] + math.radians(d)
        self.state, self.path, self.target, self.remaining = "turning", [], None, None
        self.text = f"turning {d:+.0f} deg"
        self.cmd = f"turn {d:+.0f} deg"
        self._best, self._since = 1e9, 0

    def go(self, target, pose) -> None:
        if isinstance(target, str) and target.strip().lower() == "stop":
            self.stop()
            return
        try:
            tx, ty = float(target[0]), float(target[1])
        except (TypeError, ValueError, IndexError):
            self.state, self.text = "blocked", f"bad go_to {target!r}: use [x, y] in metres or \"stop\""
            return
        t = [round(tx, 2), round(ty, 2)]
        if t == self.target and self.state in ("driving", "reached"):
            return                                    # same order again: keep going
        self.target, self._replans, self.unreachable = t, 0, []
        self.cmd = f"go_to {t}"
        if self.pl is None:
            self.state, self.text, self.remaining = "blocked", "go_to is disabled in this arena", None
            return
        g = self.pl.nearest_free(self.pl.cell(tx, ty), max_r=5)
        if g is None:
            self.state, self.text, self.remaining = "blocked", f"blocked: ({tx:.2f}, {ty:.2f}) is inside an obstacle", None
            self.unreachable = [t]
            return
        self.goal_cell = g
        self.goal_xy = self.pl.xy(*g)
        self._plan(pose)

    def _plan(self, pose) -> None:
        path = self.pl.path((pose[0], pose[1]), self.goal_cell)
        if path is None:
            self.state, self.path, self.remaining = "blocked", [], None
            self.text = f"blocked: no free path to {self.target}"
            self.unreachable = [self.target]
            return
        self.path, self.state = path, "driving"
        self._best, self._since = 1e9, 0
        self._ver = self.pl.version
        self.end_xy = path[-1]

    def _no_progress(self, rem: float, ticks: int = 20) -> bool:
        """True after ~ticks control ticks without getting closer (robot pushed against something)."""
        if rem < self._best - 0.02:
            self._best, self._since = rem, 0
            return False
        self._since += 1
        return self._since > ticks

    def step(self, pose) -> Optional[Tuple[float, float]]:
        if self._halt:
            self._halt = False
            return 0.0, 0.0
        if self.state == "turning":
            err = self.turn_yaw - pose[2]
            err = math.atan2(math.sin(err), math.cos(err))
            self.remaining = abs(math.degrees(err))
            if abs(err) < 0.05:
                self.state, self.text, self.remaining = "reached", f"turned {self.turn_deg:+.0f} deg", 0.0
                return 0.0, 0.0
            if self._no_progress(self.remaining / 57.3):
                self.state, self.text = "blocked", f"blocked: cannot turn, {self.remaining:.0f} deg left"
                return 0.0, 0.0
            return 0.0, math.copysign(max(0.5, min(0.8 * self.max_ang, 3.0 * abs(err))), err)
        if self.state == "moving":
            done = math.hypot(pose[0] - self.move_from[0], pose[1] - self.move_from[1])
            rem = abs(self.move_dist) - done
            self.remaining = max(0.0, rem)
            if rem < 0.02:
                self.state, self.text, self.remaining = "reached", f"moved {self.move_dist:+.2f} m", 0.0
                return 0.0, 0.0
            if self._no_progress(rem):
                self.state = "blocked"
                self.text = f"blocked: obstacle after {done:.2f} of {abs(self.move_dist):.2f} m"
                return 0.0, 0.0
            err = math.atan2(math.sin(self.move_yaw - pose[2]), math.cos(self.move_yaw - pose[2]))
            lin = math.copysign(min(self.speed, 0.8 * rem + 0.05), self.move_dist)
            return lin, float(np.clip(2.0 * err, -0.5, 0.5))
        if self.state != "driving":
            return None
        if self._backup > 0:                           # stuck on a corner: back off, then replan
            self._backup -= 1
            if self._backup == 0:
                self._plan(pose)
                if self.state != "driving":
                    return 0.0, 0.0
            return -0.15, 0.0
        x, y, yaw = pose
        if self._ver != self.pl.version:               # new objects seen: go around them if they are in the way
            self._ver = self.pl.version
            if self.pl.path_blocked(self.path[3:40]):  # (not the first steps: the rover may be next to one)
                self._plan(pose)
                if self.state != "driving":
                    return 0.0, 0.0
        while len(self.path) > 1 and math.hypot(self.path[0][0] - x, self.path[0][1] - y) < 0.25:
            self.path.pop(0)
        gx, gy = self.goal_xy
        if math.hypot(gx - x, gy - y) < 0.15:
            self.state, self.path, self.remaining = "reached", [], 0.0
            self.text = f"reached {self.target}"
            return 0.0, 0.0
        gi, gj = self.goal_cell
        if self.pl.dyn[gj, gi] and math.hypot(self.end_xy[0] - x, self.end_xy[1] - y) < 0.15:
            self.state, self.path, self.remaining = "reached", [], 0.0
            self.text = f"reached the closest free spot to {self.target}: an object is in the way"
            return 0.0, 0.0
        rem, cur = 0.0, (x, y)
        for q in self.path:
            rem += math.hypot(q[0] - cur[0], q[1] - cur[1])
            cur = q
        self.remaining = rem
        self.text = f"driving to {self.target}, {rem:.1f} m to go"
        if rem < self._best - 0.1:
            self._best, self._since = rem, 0
        else:
            self._since += 1
            if self._since > 15:                       # ~1.5 s with no progress: back off and replan
                self._replans += 1
                if self._replans > 3:
                    self.state, self.path = "blocked", []
                    self.text = f"blocked: stuck at ({x:.2f}, {y:.2f}) on the way to {self.target}"
                    return 0.0, 0.0
                self._backup, self._since = 6, 0
                return -0.15, 0.0
        tx, ty = self.path[0]
        err = math.atan2(ty - y, tx - x) - yaw
        err = math.atan2(math.sin(err), math.cos(err))
        ang = float(np.clip(2.5 * err, -0.8 * self.max_ang, 0.8 * self.max_ang))
        lin = 0.0 if abs(err) > 1.0 else self.speed * max(0.0, math.cos(err)) ** 2
        lin = min(lin, 0.6 * math.hypot(gx - x, gy - y) + 0.08)
        return lin, ang
