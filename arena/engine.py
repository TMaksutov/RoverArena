"""
ArenaEngine: scene + robots + brains + recording.

Fixed-rate loop: the rovers move at ``physics_hz`` (kinematic, see robot.py); every 1/control_hz s
each robot is observed (bump + pose + task, a camera photo on request), the observation goes to
its brain, and the returned Action drives the motors. Robot cameras are drawn by three.js in a
headless Chrome (arena/render3.py), on the GPU when there is one.

Timing modes
  * "lockstep" : the sim waits (up to ``action_timeout`` s) for every brain each
                 tick. Deterministic, good for development and slow LLM brains.
  * "realtime" : a brain has ``step_budget`` s to answer. Late -> the robot keeps
                 its last command (``on_timeout="repeat"``) or stops ("stop").
                 Brains that are still thinking get no new observation.

Equal rules for everyone are enforced here and in WheeledRobot (speed,
acceleration, sensor resolution, message rate/length).
Ground truth (poses, scene objects, reports, scores) is recorded server-side only.
"""
from __future__ import annotations

import json
import math
import os
import time
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional

import numpy as np
from PIL import Image

from .agent_api import Action
from .brain import BrainHandle
from .robot import RobotSpec, WheeledRobot
from .scenes import Scene, SceneInfo
from .world import BASE_Z, World, quat_yaw, robot_shapes


VISIT_STEP = 0.25        # metres between points of obs.visited
SEEN_CELL = 0.25         # size of the squares in obs.seen
COLLIDE_RES = 0.02       # collision grid cell (m)
COLLIDE_TOP = 0.20       # the rover bumps into solids up to this height


@dataclass
class Rules:
    """Limits that are the same for every participant."""
    penalize_robot_contact: bool = False     # pushing other robots is allowed


@dataclass
class Participant:
    name: str
    robot: WheeledRobot
    brain: BrainHandle
    task_text: str = ""
    last_action: Action = field(default_factory=Action)
    out_dir: str = ""
    log_file: Optional[object] = None
    tools_file: Optional[object] = None   # tools.jsonl: every skill call of the brain and its result
    nav_seen: tuple = ("idle", None)      # last (nav state, target) written to tools.jsonl
    nav_call: object = None               # (tool, args) of a go_to / turn / move, logged after its first step
    frames_saved: int = 0
    collisions: int = 0
    late_ticks: int = 0
    distance: float = 0.0
    last_xy: Optional[tuple] = None
    nav: object = None              # go_to / turn helper (arena/navmap.Navigator)
    look_pending: bool = False      # brain asked for a photo: send rgb/depth with the next obs
    look_ready_at: float = 0.0      # sim time when look works again (cooldown)
    look_error: Optional[str] = None
    visited: list = field(default_factory=list)   # (x, y) every VISIT_STEP metres driven
    seen: list = field(default_factory=list)      # centres of SEEN_CELL squares the camera has seen
    seen_set: set = field(default_factory=set)
    look_frame: object = None       # (depth, view matrix) of the last photo, for pixel_to_map
    pixel_queries: object = None    # Action.pixel_to_map waiting for the next obs
    still_ticks: int = 0            # ticks with a motion command but no movement (-> "stuck")
    finished: bool = False          # the brain sent Action(finish=...): robot stands, gets no more obs
    human_inbox: list = field(default_factory=list)   # live chat messages waiting for the next obs
    manual: Optional[list] = None                      # sandbox arrow keys: [linear, angular, wall time]
    human_log: list = field(default_factory=list)     # everything delivered: {"t", "text"}
    usage: dict = field(default_factory=lambda: {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0,
                                                 "latency_s": 0.0, "models": []})


class ArenaEngine:
    def __init__(self, physics_hz: int = 60, control_hz: int = 10,
                 camera_hz: float = 0.0, look_cooldown_s: float = 5.0,
                 mode: str = "lockstep", action_timeout: float = 10.0, step_budget: float = 0.2,
                 on_timeout: str = "repeat", rules: Optional[Rules] = None,
                 out_dir: str = "output", run_name: Optional[str] = None, seed: int = 0,
                 camera_light=None, camera_renderer: str = "auto", robot: Optional[dict] = None,
                 nav_map: Optional[dict] = None, chat_file: Optional[str] = None, live: bool = False):
        """camera_light: None (lit scene) or "flat" (no shading, full ambient light: good for
            dark scanned scenes), the same for everyone.
        camera_renderer: "auto" (GPU if there is one, else CPU), "gpu" or "cpu" (three.js in a
            headless Chrome or Edge).
        robot: overrides for the robot body, the same for everyone, e.g.
            {"cam_width": 160, "cam_height": 120}.
        live: write <run>/live_poses.json (~30 per second) for the web UI's 3D view and camera."""
        assert mode in ("lockstep", "realtime")
        self.physics_hz = physics_hz
        self.control_hz = control_hz
        # the camera works on request (Action.look); camera_hz > 0 adds automatic photos
        self.camera_every = max(1, round(control_hz / camera_hz)) if camera_hz > 0 else 0
        self.look_cooldown_s = float(look_cooldown_s)
        self.mode = mode
        self.realtime = mode == "realtime"
        self.action_timeout = action_timeout
        self.step_budget = step_budget
        self.on_timeout = on_timeout
        self.rules = rules or Rules()
        self.seed = seed
        self.chat_file, self._chat_pos = chat_file, 0     # live chat: JSON lines {"to", "text"} appended by a UI
        mode3 = {"three": "auto", "three-gpu": "gpu", "three-cpu": "cpu"}.get(camera_renderer, camera_renderer)
        if mode3 not in ("auto", "gpu", "cpu"):
            raise ValueError(f"camera_renderer must be auto, gpu or cpu, not {camera_renderer!r}")
        self.three_mode = mode3
        self.three = None
        self.camera_light = camera_light
        allowed = {"cam_width", "cam_height", "cam_fov_deg"}
        bad = set(robot or {}) - allowed
        if bad:
            raise ValueError(f"robot overrides not allowed: {sorted(bad)} (allowed: {sorted(allowed)})")
        self.robot_overrides = dict(robot or {})
        self.live = live
        self._live_t = 0.0
        self._live_key = None
        # map handed to every brain at start (ROS occupancy grid + point cloud) and go_to planner
        self.nav_cfg = {"enabled": True, "resolution": 0.05, "go_to": True, "go_to_speed": 0.45}
        self.nav_cfg.update(nav_map or {})
        self.raw_map = None
        self.planner = None
        self.world: Optional[World] = None
        self.grid = None
        self.scene_info: Optional[SceneInfo] = None
        self.participants: Dict[str, Participant] = {}
        run_name = run_name or "run_" + time.strftime("%Y%m%d_%H%M%S")
        self.run_dir = os.path.abspath(os.path.join(out_dir, run_name))
        os.makedirs(self.run_dir, exist_ok=True)
        self.step = 0
        self.sim_time = 0.0
        self.reports: List[dict] = []
        self._scene3d_path = None

    # ---------------------------------------------------------------- setup
    def load_scene(self, scene: Scene) -> SceneInfo:
        self.world = World()
        self.scene_info = scene.build(self.world)
        self.world.flat = self.camera_light == "flat"
        x0, y0, x1, y1 = self.scene_info.bounds
        self.grid = self.world.grid((x0 - 1, y0 - 1, x1 + 1, y1 + 1), COLLIDE_RES,
                                    max(0.03, self.world.floor_cut), COLLIDE_TOP)
        if self.nav_cfg.get("enabled", True):     # before robots exist, so they are not on the map
            from .mapdata import RawMap
            self.raw_map = RawMap.from_world(self.world, self.scene_info, res=self.nav_cfg.get("resolution", 0.05))
            self.raw_map.save(os.path.join(self.run_dir, "map"))
            if self.nav_cfg.get("go_to", True):
                from .navmap import Planner
                self.planner = Planner(self.raw_map)
        with open(os.path.join(self.run_dir, "scene_ground_truth.json"), "w", encoding="utf-8") as f:
            json.dump({"scene": self.scene_info.name,
                       "bounds": self.scene_info.bounds,
                       "overview_camera": list(self.scene_info.overview_camera),
                       "rooms": self.scene_info.rooms,
                       "spawn_points": {k: asdict(v) for k, v in self.scene_info.spawn_points.items()},
                       "objects": [asdict(o) for o in self.scene_info.objects]}, f, indent=2)
        return self.scene_info

    def _robots(self) -> List[WheeledRobot]:
        return [pt.robot for pt in self.participants.values()]

    def _poses(self) -> Dict[int, list]:
        """World pose [x, y, z, qx, qy, qz, qw] of every robot (the only things that move)."""
        out = {}
        for r in self._robots():
            pos, orn = r.body_pose()
            out[r.body] = list(pos) + list(orn)
        return out

    def _sync_world(self) -> None:
        for r in self._robots():
            self.world.set_pose(r.body, *r.body_pose())

    def _export_scene3d(self) -> str:
        """<run>/scene3d.json for the web UI's 3D view and the three.js cameras (once per run)."""
        if self._scene3d_path is None:
            self._sync_world()
            first = next(iter(self.participants.values()), None)
            cam = None
            if first is not None:
                s = first.robot.spec
                cam = {"w": s.cam_width, "h": s.cam_height, "fov": s.cam_fov_deg, "near": s.cam_near,
                       "far": s.cam_far, "offset": list(s.cam_offset), "pitch_deg": s.cam_pitch_deg,
                       "base_z": BASE_Z}
            path = os.path.join(self.run_dir, "scene3d.json")
            self._scene3d_path = self.world.export(path, robot=first.robot.body if first else None, cam=cam)
        return self._scene3d_path

    def _start_three(self) -> None:
        from .render3 import BrowserRenderer
        s = next(iter(self.participants.values())).robot.spec
        t = time.perf_counter()
        try:
            self.three = BrowserRenderer(self._export_scene3d(), s.cam_width, s.cam_height,
                                         s.cam_fov_deg, s.cam_near, s.cam_far, mode=self.three_mode)
        except Exception as e:
            raise RuntimeError(f"robot cameras need Chrome or Edge (three.js renderer): {e}") from e
        print(f"robot cameras: three.js on {'GPU' if self.three.on_gpu else 'CPU'} ({self.three.gl}), "
              f"ready in {time.perf_counter() - t:.1f}s", flush=True)

    def _render(self, robots: List[WheeledRobot]) -> List[tuple]:
        if self.three is None:
            self._start_three()
        return self.three.render(self._poses(), [r.camera_eye_target() for r in robots])

    def _render_one(self, robot: WheeledRobot) -> tuple:
        return self._render([robot])[0]

    def _pool_render(self, robots: List[WheeledRobot]) -> None:
        """Render the given robots' cameras in one batch; results wait in robot.frame_cache."""
        if robots:
            for r, frame in zip(robots, self._render(robots)):
                r.frame_cache = frame

    def add_participant(self, name: str, brain: BrainHandle, spawn, color=(0.85, 0.85, 0.88, 1),
                        task=None, brain_info: Optional[dict] = None) -> Participant:
        """task: the robot's standing instruction (plain text); the human chats with it live."""
        assert self.scene_info is not None, "load_scene() first"
        if isinstance(spawn, str):
            sp = self.scene_info.spawn_points[spawn]
            x, y, yaw = sp.x, sp.y, sp.yaw
        else:
            x, y = spawn[0], spawn[1]
            yaw = math.radians(spawn[2]) if len(spawn) > 2 else 0.0
        body = self.world.add(robot_shapes(color), pos=(x, y, BASE_Z), orn=quat_yaw(yaw), dynamic=True)
        # one spec for everyone: participants cannot change their body
        robot = WheeledRobot(body, name, (x, y), yaw, RobotSpec(**self.robot_overrides), grid=self.grid,
                             render=self._render_one)
        robot.others = (lambda r=robot: [o for o in self._robots() if o is not r])
        robot._depth = robot._contacts(robot.get_pose())
        out_dir = os.path.join(self.run_dir, name)
        os.makedirs(os.path.join(out_dir, "frames"), exist_ok=True)
        agent_dir = os.path.join(out_dir, "agent")
        os.makedirs(agent_dir, exist_ok=True)
        task_text = task or ""
        part = Participant(name, robot, brain, task_text, out_dir=out_dir,
                           log_file=open(os.path.join(out_dir, "log.jsonl"), "w", encoding="utf-8", buffering=1),
                           tools_file=open(os.path.join(out_dir, "tools.jsonl"), "w", encoding="utf-8"))
        from .navmap import Navigator
        part.nav = Navigator(self.planner, robot.spec.max_linear, robot.spec.max_angular,
                             speed=self.nav_cfg.get("go_to_speed", 0.45))
        self.participants[name] = part
        s = robot.spec
        info = {"robot_name": name, "agent_dir": agent_dir, "control_hz": self.control_hz,
                "camera_hz": self.control_hz / self.camera_every if self.camera_every else 0.0,
                "look_cooldown_s": self.look_cooldown_s,
                "camera": {"width": s.cam_width, "height": s.cam_height, "fov_deg": s.cam_fov_deg,
                           "hfov_deg": round(math.degrees(2 * math.atan(math.tan(math.radians(s.cam_fov_deg) / 2)
                                                                    * s.cam_width / s.cam_height)), 1)},
                "max_linear": s.max_linear, "max_angular": s.max_angular,
                "mode": self.mode, "step_budget": self.step_budget,
                "seed": self.seed + len(self.participants)}
        if self.raw_map is not None:
            info["map_dir"] = self.raw_map.save(os.path.join(agent_dir, "map"))
            info["map"] = self.raw_map.to_info()
            info["go_to"] = self.planner is not None
        info.update(brain_info or {})
        brain.start(info)
        if brain.error:
            print(f"[{name}] brain failed to start:\n{brain.error}")
        return part

    def wait_for_remote_brains(self, timeout: float = 300.0) -> None:
        pending = [pt for pt in self.participants.values() if hasattr(pt.brain, "connected")]
        if not pending:
            return
        print("Waiting for remote brains: " + ", ".join(pt.name for pt in pending))
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < timeout:
            if all(pt.brain.connected.is_set() for pt in pending):
                return
            time.sleep(1 / 30)
        print("timeout: starting without " + ", ".join(pt.name for pt in pending
                                                       if not pt.brain.connected.is_set()))

    def say(self, name: str, text: str) -> None:
        """A human message to robot ``name`` ("*" = all); it arrives in the next obs.human."""
        for part in self.participants.values():
            if name in ("*", "", None, part.name):
                part.human_inbox.append(str(text)[:1000])

    def _poll_chat(self) -> None:
        if not self.chat_file or not os.path.isfile(self.chat_file):
            return
        with open(self.chat_file, encoding="utf-8") as f:
            f.seek(self._chat_pos)
            data = f.read()
        end = data.rfind("\n") + 1                  # only whole lines
        self._chat_pos += len(data[:end].encode("utf-8"))
        for line in data[:end].splitlines():
            try:
                m = json.loads(line)
                if "drive" in m:
                    self._drive(m.get("to", "*"), m["drive"])
                elif "goto" in m:
                    self._goto(m.get("to", "*"), m["goto"])
                elif "halt" in m:
                    self._halt(m.get("to", "*"))
                else:
                    self.say(m.get("to", "*"), m["text"])
            except (ValueError, KeyError, AttributeError, TypeError):
                pass

    def _drive(self, name: str, cmd) -> None:
        """Driving by hand from the web UI (sandbox arrow keys): [linear m/s, angular rad/s].
        Overrides the agent while held; [0, 0] or no update for 0.6 s hands the robot back."""
        lin, ang = float(cmd[0]), float(cmd[1])
        for part in self.participants.values():
            if name in ("*", "", None, part.name):
                if abs(lin) < 1e-6 and abs(ang) < 1e-6:
                    if part.manual is not None:
                        part.manual = None
                        part.robot.stop()
                else:
                    if part.manual is None and part.nav is not None:
                        part.nav.cancel()
                    part.manual = [lin, ang, time.perf_counter()]

    def _goto(self, name: str, xy) -> None:
        """A click on the sandbox map: plan a path to that point with the robot's own go_to navigation."""
        x, y = float(xy[0]), float(xy[1])
        for part in self.participants.values():
            if name in ("*", "", None, part.name) and part.nav is not None:
                part.manual = None
                part.nav.go((x, y), part.robot.get_pose())
                self._tool(part, "go_to", f"[{x:.2f}, {y:.2f}]", "map click")
                part.human_inbox.append(f"Drive to the map point [{x:.2f}, {y:.2f}] I clicked.")   # the agent hears it too

    def _halt(self, name: str) -> None:
        """A right click on the sandbox map: stop the robot and drop its planned path."""
        for part in self.participants.values():
            if name in ("*", "", None, part.name):
                part.manual = None
                if part.nav is not None:
                    part.nav.stop()
                part.robot.stop()
                self._tool(part, "cancel", "(map right click)", "stopped")
                part.human_inbox.append("Stop (map right click).")

    def _apply_manual(self) -> None:
        for part in self.participants.values():
            if part.manual is None:
                continue
            if time.perf_counter() - part.manual[2] > 0.6:      # the page stopped sending: let go
                part.manual = None
                part.robot.stop()
                continue
            if part.nav is not None:
                part.nav.cancel()
            part.robot.set_velocity(part.manual[0], part.manual[1])

    def _deliver_human(self, part) -> list:
        msgs = []
        msgs += part.human_inbox
        part.human_inbox = []
        out = [{"t": round(self.sim_time, 1), "text": m} for m in msgs if m]
        for m in out:
            print(f"[{part.name}] human @ {m['t']:.1f} s: {m['text']}")
        part.human_log += out
        return out

    def _control_tick(self, frame_every: int) -> None:
        self._poll_chat()
        self._agents_tick(frame_every)
        self._apply_manual()                 # arrow keys in the sandbox win over the agent

    def _agents_tick(self, frame_every: int) -> None:
        parts = list(self.participants.values())
        obs_by_name = {}
        plan = []
        for pt in parts:                 # sandbox: a new message wakes a robot that said it was done
            if pt.finished and pt.human_inbox:
                pt.finished = False
                print(f"[{pt.name}] sandbox: new message, robot continues", flush=True)
        parts = [pt for pt in parts if not pt.finished]
        for idx, part in enumerate(parts):
            # cameras are staggered: each tick renders only ~1/camera_every of the robots,
            # so 50 robots at 1 Hz do not all render in the same tick
            cam_tick = part.look_pending or bool(self.camera_every and (self.step + idx) % self.camera_every == 0)
            save_tick = bool(frame_every) and self.step % frame_every == 0
            idle = part.brain.error or part.brain.busy()
            need = (cam_tick and not idle) or (save_tick and len(parts) <= 4)
            plan.append((part, cam_tick, save_tick, need))
        self._pool_render([pl[0].robot for pl in plan if pl[3]])
        for part, cam_tick, save_tick, _ in plan:
            rgb = part.robot.frame_cache[0] if part.robot.frame_cache is not None else None
            if not (part.brain.error or part.brain.busy()):
                obs = part.robot.observe(self.step, self.sim_time, part.task_text, camera=cam_tick)
                part.look_pending = False
                obs.human = self._deliver_human(part)
                pose = part.robot.get_pose()
                if obs.depth is not None:
                    part.look_frame = (obs.depth, part.robot.view_matrix())
                if part.pixel_queries:
                    obs.pixels = self._pixels_to_map(part)
                    res = [p.get("error") or [round(float(v), 2) for v in p["xy"]] + [round(p.get("dist_m") or 0, 1)]
                           if (p.get("xy") or p.get("error")) else None for p in obs.pixels]
                    self._tool(part, "pixel_to_map", f"{len(part.pixel_queries)} px",
                               f"first [x, y, dist_m] = {res[0] if res else None}")
                else:
                    obs.pixels = []
                part.pixel_queries = None
                if cam_tick and self.raw_map is not None:
                    s = part.robot.spec
                    hfov = math.degrees(2 * math.atan(math.tan(math.radians(s.cam_fov_deg) / 2)
                                                      * s.cam_width / s.cam_height))
                    for c in self.raw_map.seen_cells(pose[0], pose[1], pose[2], hfov, cell=SEEN_CELL):
                        if c not in part.seen_set:
                            part.seen_set.add(c)
                            part.seen.append(c)
                obs.seen = list(part.seen)
                obs.pose = tuple(round(v, 4) for v in pose)
                if not part.visited or math.hypot(pose[0] - part.visited[-1][0],
                                                  pose[1] - part.visited[-1][1]) >= VISIT_STEP:
                    part.visited.append((round(pose[0], 3), round(pose[1], 3)))
                obs.visited = list(part.visited)
                obs.front_m = part.robot.front_distance()
                obs.motion = self._motion(part, obs)
                obs.look = {"ready_in_s": math.ceil(max(0.0, part.look_ready_at - self.sim_time - 1e-6) * 100) / 100,
                            "error": part.look_error}
                part.look_error = None
                if part.nav is not None:
                    obs.nav = part.nav.status()
                obs_by_name[part.name] = obs
                part.brain.send(obs)
                rgb = obs.rgb if obs.rgb is not None else rgb
            # recorded frames are independent of what the brain receives
            if save_tick and rgb is not None:
                Image.fromarray(rgb).save(os.path.join(part.out_dir, "frames", f"frame_{self.step:05d}.png"))
                part.frames_saved += 1
            part.robot.frame_cache = None       # never let a frame leak into a later tick

        wait = self.action_timeout if self.mode == "lockstep" else self.step_budget
        deadline = time.perf_counter() + wait
        for part in parts:
            if part.brain.error:
                part.robot.stop()
                self._log(part, obs_by_name.get(part.name), None)
                continue
            action = part.brain.poll(max(0.0, deadline - time.perf_counter()))
            if part.brain.error:
                print(f"[{part.name}] brain error -> robot stopped:\n{part.brain.error}")
                part.robot.stop()
            elif action is not None:
                if action.finish:
                    ans = action.finish
                    action.report = {"done": True, **(ans if isinstance(ans, dict) else
                                                       {} if ans is True else {"answer": str(ans)[:500]})}
                    action.linear = action.angular = 0.0
                    part.finished = True
                    if part.nav is not None:
                        part.nav.stop()
                    print(f"[{part.name}] finished at {self.sim_time:.1f} s: {action.report}")
                part.last_action = action
                part.robot.apply(action)
                if action.look:
                    if self.sim_time + 1e-6 >= part.look_ready_at:
                        part.look_pending = True
                        part.look_ready_at = self.sim_time + self.look_cooldown_s
                        self._tool(part, "look", "", "photo comes with the next obs")
                    else:
                        part.look_error = (f"look refused: camera ready in "
                                           f"{part.look_ready_at - self.sim_time:.1f} s")
                        self._tool(part, "look", "", part.look_error)
                if action.pixel_to_map:
                    part.pixel_queries = action.pixel_to_map
                if action.usage:
                    self._add_usage(part, action.usage)
                if part.nav is not None and part.manual is None:    # arrow keys held: agent's driving waits
                    before = (part.nav.state, part.nav.target)
                    if action.cancel:
                        part.nav.stop()
                        part.robot.stop()
                        self._tool(part, "cancel", "", part.nav.text)
                    elif action.go_to is not None:
                        part.nav.go(action.go_to, part.robot.get_pose())
                        if (part.nav.state, part.nav.target) != before:      # the same go_to every tick = one call
                            part.nav_call = ("go_to", action.go_to)
                    elif action.turn:
                        part.nav.turn(action.turn, part.robot.get_pose())
                        part.nav_call = ("turn", action.turn)
                    elif action.move:
                        part.nav.move(action.move, part.robot.get_pose())
                        part.nav_call = ("move", action.move)
                    elif action.linear or action.angular:
                        part.nav.cancel()
                    part.nav_seen = (part.nav.state, part.nav.target)
                if action.report:
                    self._tool(part, "finish" if action.finish else "report", action.report, "")
                    self.reports.append({"robot": part.name, "time": self.sim_time,
                                         "gt_pose": part.robot.get_pose(), "report": action.report})
            elif part.name in obs_by_name or part.brain.busy():
                part.late_ticks += 1
                if self.on_timeout == "stop":
                    part.robot.stop()
            if part.nav is not None and not part.brain.error and part.manual is None:
                cmd = part.nav.step(part.robot.get_pose())
                now = (part.nav.state, part.nav.target)
                if part.nav_call:
                    self._tool(part, *part.nav_call, part.nav.text)
                    part.nav_call = None
                elif now != part.nav_seen and now[0] in ("reached", "blocked"):   # result of go_to / turn / move
                    self._tool(part, "result", part.nav.cmd or "", part.nav.text)
                part.nav_seen = now
                if cmd is not None:
                    part.robot.set_velocity(*cmd)
            self._log(part, obs_by_name.get(part.name), action)

    # -------------------------------------------------------------- helpers for obs
    def _motion(self, part: Participant, obs) -> dict:
        """Compact state for fast loops: what the robot is doing right now."""
        v, w = part.robot.get_velocity()
        nav = part.nav
        auto = nav is not None and nav.state in ("driving", "turning", "moving")
        cl, ca = part.robot.command
        manual = not auto and (abs(cl) > 1e-3 or abs(ca) > 1e-3)
        if (auto or manual) and abs(v) < 0.02 and abs(w) < 0.05:
            part.still_ticks += 1
        else:
            part.still_ticks = 0
        if part.still_ticks >= self.control_hz:          # ~1 s commanded but not moving
            state = "stuck"
        elif auto:
            state = nav.state
        elif manual:
            state = "manual"
        elif nav is not None and nav.state in ("reached", "blocked"):
            state = nav.state
        else:
            state = "idle"
        if auto or (nav is not None and nav.state in ("reached", "blocked")):
            cmd = nav.cmd
        elif manual:
            cmd = f"linear {cl:+.2f} angular {ca:+.2f}"
        else:
            cmd = None
        rem = nav.remaining if auto else None
        return {"state": state, "cmd": cmd, "v": round(v, 2), "w": round(w, 2),
                "remaining": None if rem is None else round(rem, 2),
                "front_m": obs.front_m, "bump": obs.collided}

    def _pixels_to_map(self, part: Participant) -> list:
        """Action.pixel_to_map -> map (x, y) of each pixel of the last photo, from its depth."""
        out = []
        if part.look_frame is None:
            return [{"uv": q, "error": "no photo yet: send look first"} for q in part.pixel_queries]
        depth, view = part.look_frame
        s = part.robot.spec
        H, W = depth.shape
        inv = np.linalg.inv(np.array(view, dtype=np.float64).reshape(4, 4).T)
        ty = math.tan(math.radians(s.cam_fov_deg) / 2)
        tx = ty * W / H
        for q in part.pixel_queries[:20]:
            try:
                u, v = float(q[0]), float(q[1])
            except (TypeError, ValueError, IndexError):
                out.append({"uv": q, "error": "use [u, v]: column, row in pixels"})
                continue
            if not (0 <= u < W and 0 <= v < H):
                out.append({"uv": [u, v], "error": f"outside the {W}x{H} photo"})
                continue
            d = float(depth[int(v), int(u)])
            if d >= s.cam_far * 0.99:
                out.append({"uv": [u, v], "error": "nothing there (too far)"})
                continue
            nx, ny = 2 * (u + 0.5) / W - 1, 1 - 2 * (v + 0.5) / H
            pt = inv @ np.array([nx * tx * d, ny * ty * d, -d, 1.0])
            eye = inv[:3, 3]
            out.append({"uv": [u, v], "xy": [round(pt[0], 2), round(pt[1], 2)], "z": round(pt[2], 2),
                        "dist_m": round(float(np.hypot(pt[0] - eye[0], pt[1] - eye[1])), 2)})
        return out

    def _add_usage(self, part: Participant, u: dict) -> None:
        t = part.usage
        t["calls"] += 1
        for k in ("prompt_tokens", "completion_tokens"):
            try:
                t[k] += int(u.get(k) or 0)
            except (TypeError, ValueError):
                pass
        try:
            t["latency_s"] = round(t["latency_s"] + float(u.get("latency_s") or 0.0), 3)
        except (TypeError, ValueError):
            pass
        m = u.get("model")
        if isinstance(m, str) and m not in t["models"] and len(t["models"]) < 10:
            t["models"].append(m[:100])

    def _log(self, part: Participant, obs, action) -> None:
        x, y, yaw = part.robot.get_pose()
        if part.last_xy is not None:
            part.distance += math.hypot(x - part.last_xy[0], y - part.last_xy[1])
        part.last_xy = (x, y)
        collided = bool(obs.collided) if obs is not None else part.robot.is_colliding()
        if collided and not self.rules.penalize_robot_contact:     # only walls/furniture count
            others = {o.robot.body for o in self.participants.values() if o is not part}
            collided = part.robot.is_colliding(also_ignore=others)
        part.collisions += int(collided)

        a = part.last_action
        rec = {"step": self.step, "t": round(self.sim_time, 3),
               "gt_pose": [round(x, 3), round(y, 3), round(yaw, 3)],
               "cmd": [round(a.linear, 3), round(a.angular, 3)], "fresh_action": action is not None,
               "collided": collided,
               "brain_error": bool(part.brain.error), "look": bool(action is not None and action.look),
               "nav": part.nav.state if part.nav is not None else None}
        nv = part.nav
        if nv is not None and nv.path and nv.target is not None:      # the planned path, for the UI map
            rec["nav_path"] = [[round(x, 2), round(y, 2)]] + [[round(px, 2), round(py, 2)] for px, py in nv.path]
            rec["nav_target"] = [round(nv.target[0], 2), round(nv.target[1], 2)]
        if obs is not None and obs.human:
            rec["human"] = obs.human
        if action is not None and action.usage:
            rec["usage"] = {k: action.usage.get(k) for k in ("model", "prompt_tokens", "completion_tokens", "latency_s")}
        part.log_file.write(json.dumps(rec) + "\n")

    def _tool(self, part, name, args, result) -> None:
        """One skill call of the brain (or the result of one): tools.jsonl + a console line."""
        if part.tools_file is None:
            return
        def rnd(v):
            return round(v, 2) if isinstance(v, float) else [rnd(x) for x in v] if isinstance(v, (list, tuple)) else                 {k: rnd(x) for k, x in v.items()} if isinstance(v, dict) else v
        args = rnd(args)
        part.tools_file.write(json.dumps({"t": round(self.sim_time, 1), "tool": name, "args": args,
                                          "result": result}, default=str) + "\n")
        part.tools_file.flush()
        a = json.dumps(args, default=str) if not isinstance(args, str) else args
        print(f"[{part.name}] tool @ {self.sim_time:.1f}s: {name}({a}) -> {result}", flush=True)

    # ------------------------------------------------------------------ run
    def run(self, duration: float = 3600.0, frame_every: int = 5) -> dict:
        """Run for ``duration`` simulated seconds (or until the process is stopped)."""
        if self.participants:
            self._export_scene3d()
            if self.three is None:
                self._start_three()
        self.wait_for_remote_brains()
        substeps = max(1, self.physics_hz // self.control_hz)
        dt = 1.0 / self.physics_hz
        ticks = int(duration * self.control_hz)
        wall0 = time.perf_counter()
        sim0 = self.sim_time
        robots = self._robots()
        for _ in range(ticks):
            self._control_tick(frame_every)
            for _ in range(substeps):
                for r in robots:            # everyone moves, then every move is checked
                    r.propose(dt)
                for r in robots:
                    r.resolve()
                self.sim_time += dt
                if self.live:
                    self._live_update()
                if self.realtime:
                    lag = (self.sim_time - sim0) - (time.perf_counter() - wall0)
                    if lag > 0:
                        time.sleep(lag)
            self.step += 1
        self._sync_world()
        return self.summary(time.perf_counter() - wall0)

    def _live_update(self) -> None:
        """<run>/live_poses.json for the web UI (3D view and the first robot's camera), <= 30 per second."""
        now = time.perf_counter()
        if now - self._live_t < 1 / 30:
            return
        poses = {str(b): [round(v, 4) for v in p] for b, p in self._poses().items()}
        if poses == self._live_key:
            return
        self._live_t, self._live_key = now, poses
        path = os.path.join(self.run_dir, "live_poses.json")
        try:
            with open(path + ".tmp", "w", encoding="utf-8") as f:
                json.dump({"t": round(self.sim_time, 2), "poses": poses}, f)
            os.replace(path + ".tmp", path)
        except PermissionError:            # Windows: the web UI is reading it right now
            pass

    def summary(self, wall: float) -> dict:
        s = {"run_dir": self.run_dir, "mode": self.mode, "sim_seconds": round(self.sim_time, 2),
             "wall_seconds": round(wall, 2), "realtime_factor": round(self.sim_time / max(wall, 1e-6), 3),
             "robots": {}}
        if self.mode == "realtime" and wall > 5 and self.sim_time / wall < 0.95:
            print(f"WARNING: the sim ran slower than real time ({self.sim_time / wall:.2f}x): "
                  f"the brain got more thinking per sim second than in a real-time run")
        for part in self.participants.values():
            r = {"frames_saved": part.frames_saved, "distance_m": round(part.distance, 2),
                 "collision_ticks": part.collisions, "late_ticks": part.late_ticks,
                 "final_pose": [round(v, 2) for v in part.robot.get_pose()],
                 "brain_error": part.brain.error, "llm_usage": part.usage, "finished": part.finished,
                 "human": part.human_log}
            s["robots"][part.name] = r
            if hasattr(part.brain, "end"):
                part.brain.end({})
        s["reports"] = self.reports
        with open(os.path.join(self.run_dir, "summary.json"), "w", encoding="utf-8") as f:
            json.dump(s, f, indent=2, default=str)
        return s

    def close(self) -> None:
        for part in self.participants.values():
            part.brain.close()
            if part.log_file:
                part.log_file.close()
            if part.tools_file:
                part.tools_file.close()
        if self.three is not None:
            self.three.close()
            self.three = None
