"""
Example brain: explores with the map + pose and the built-in go_to planner.

At reset it loads the map the arena gave it (ROS occupancy grid in info["map_dir"]).
Then it keeps picking a free point it has not been near yet, sends Action(go_to=[x, y]),
and waits for obs.nav to say "reached" or "blocked". It also prints the map once as a
spreadsheet-style ASCII grid (arena.mapdata.to_ascii): the kind of text an LLM brain could get.
"""
import math
import random

import numpy as np
from scipy import ndimage

from arena.agent_api import Action, BaseAgent, Observation
from arena.mapdata import FREE, load_map, to_ascii


class MapExplorer(BaseAgent):
    def reset(self, info):
        self.name = info["robot_name"]
        self.rng = random.Random(info.get("seed", 0))
        self.img, self.meta, self.points = load_map(info["map_dir"])
        res, (ox, oy) = self.meta["resolution"], self.meta["origin"][:2]
        h = self.img.shape[0]
        rows, cols = np.nonzero(self.img == FREE)          # row 0 = north edge
        free = np.stack([ox + (cols + 0.5) * res, oy + (h - 1 - rows + 0.5) * res], axis=1)
        # only points the rover can really drive to: free cells (shrunk by its radius) connected to its start
        mask = ndimage.binary_erosion(self.img == FREE, iterations=max(1, int(0.3 / res)))
        lab, _ = ndimage.label(mask)
        self.lab, self.res, self.org, self.h = lab, res, (ox, oy), h
        self.free_all = free
        self.free = free
        self.visited = []
        self.goal = None
        self.comp = None
        self.printed = False
        self.min_hop = float(self.config.get("min_hop_m", 1.5))

    def _reachable(self, x, y):
        """Candidate points in the same drivable region as the robot (computed once, from its first pose)."""
        c = int((x - self.org[0]) / self.res); r = self.h - 1 - int((y - self.org[1]) / self.res)
        r = min(max(r, 0), self.h - 1); c = min(max(c, 0), self.lab.shape[1] - 1)
        k = self.lab[r, c]
        if k == 0:                                           # robot sits on a shrunk cell: take the nearest region
            rr, cc = np.nonzero(self.lab)
            i = np.argmin((rr - r) ** 2 + (cc - c) ** 2)
            k = self.lab[rr[i], cc[i]]
        rows = self.h - 1 - ((self.free_all[:, 1] - self.org[1]) / self.res).astype(int)
        cols = ((self.free_all[:, 0] - self.org[0]) / self.res).astype(int)
        ok = self.lab[np.clip(rows, 0, self.h - 1), np.clip(cols, 0, self.lab.shape[1] - 1)] == k
        pts = self.free_all[ok]
        return pts[:: max(1, len(pts) // 3000)]

    def _pick(self, x, y):
        if self.comp is None:
            self.comp = self.free = self._reachable(x, y)
        best, best_score = None, -1e9
        for _ in range(60):
            px, py = self.free[self.rng.randrange(len(self.free))]
            d = math.hypot(px - x, py - y)
            if d < self.min_hop:
                continue
            near = min((math.hypot(px - vx, py - vy) for vx, vy in self.visited[-200:]), default=9.0)
            score = min(near, 4.0) * 2.0 - 0.2 * d
            if score > best_score:
                best, best_score = (round(float(px), 2), round(float(py), 2)), score
        return best

    def act(self, obs: Observation) -> Action:
        x, y, yaw = obs.pose
        if not self.printed:
            print(f"[{self.name}] map as an ASCII grid (0.5 m cells):\n" + to_ascii(self.img, self.meta, 0.5, obs.pose))
            self.printed = True
        if obs.step % 5 == 0:
            self.visited.append((x, y))
        state = obs.nav.get("state", "idle")
        if state == "blocked" and self.goal is not None:      # never retry a point the planner refused
            g = np.array(self.goal)
            keep = np.hypot(*(self.free - g).T) > 0.6
            if keep.any():
                self.free = self.free[keep]
        if self.goal is None or state in ("reached", "blocked", "idle"):
            self.goal = self._pick(x, y)
            if self.goal is None:
                return Action(0.0, 1.0)
            return Action(go_to=list(self.goal))
        return Action()


def create_agent(config):
    return MapExplorer(config)
