"""
The simulator as a ROS 2 node: MuJoCo physics + camera, map, go_to navigation, run logs.

    python -m arena.sim_node --scene build/scenes/office [--spawn corridor_w] [--task "..."] [--duration 300]

ROS 2 interface (all topics in the global namespace; JSON in std_msgs/String where noted)
  out  /clock                   rosgraph_msgs/Clock      simulated time
       /tf, /odom               tf2 / nav_msgs/Odometry  map -> base_link, ground-truth pose
       /map                     nav_msgs/OccupancyGrid   scene map (transient local), ROS map_server convention
       /arena/info              String JSON (transient local): robot_name, map_dir, camera, limits, task, ...
       /arena/state             String JSON, 10 Hz: pose, motion, front_m, nav, look, human,
                                pixels, collided, task, photo_t (the sim time of the photo that came with it)
       /camera/image_raw        sensor_msgs/Image rgb8   a photo, only after a look request
       /arena/live/camera       sensor_msgs/CompressedImage  continuous robot camera (UI), only while subscribed
       /arena/live/view         sensor_msgs/CompressedImage  free 3D view (UI), only while subscribed
  in   /cmd_vel                 geometry_msgs/Twist      drive (cancels go_to); stops after 0.6 s of silence
       /arena/action            String JSON: the brain's Action (linear, angular, go_to, turn, move, cancel, look,
                                pixel_to_map, report, finish, usage) - same fields as arena.agent_api.Action
       /arena/chat              String                   a message from the human (reaches obs.human)
       /arena/ui                String JSON: {"goto": [x, y]} | {"halt": 1}  (map clicks in the sandbox UI)
       /arena/view_cmd          String JSON: {"azimuth", "elevation", "distance"} chase-camera offsets for the 3D view
"""
from __future__ import annotations

import argparse
import io
import json
import re
import math
import os
import shutil
import sys
import time

import mujoco
import numpy as np
import rclpy
from geometry_msgs.msg import Twist, TransformStamped
from nav_msgs.msg import OccupancyGrid, Odometry
from PIL import Image as PILImage
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import CompressedImage, Image
from std_msgs.msg import String
from tf2_ros import TransformBroadcaster

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from arena.mapdata import RawMap                   # noqa: E402
from arena.navmap import Navigator, Planner       # noqa: E402

CONTROL_HZ = 10
LIVE_SLICES = 3          # live pictures per control tick: 30 per second
FRONT_MAX = 5.0
FOOT_X0, FOOT_X1 = -0.097, 0.097
MAX_LINEAR, MAX_ANGULAR = 0.9, 2.6
ACC_LINEAR, ACC_ANGULAR = 2.5, 14.0      # speeding up, m/s^2 and rad/s^2
AGENT_TIMEOUT = 120.0                    # --wait-agent: longest wait for one answer, s
BRAKE_LINEAR, BRAKE_ANGULAR = 5.0, 60.0   # slowing down: stops within ~5 cm / ~2 deg after the key is let go
CAM_W, CAM_H, CAM_FOV = 640, 360, 60.0     # 16:9, 60 deg high = about 91 deg wide
LATCHED = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE)


def jstr(d) -> String:
    m = String()
    m.data = json.dumps(d, separators=(",", ":"), default=str)
    return m


def rnd(v):
    if isinstance(v, float):
        return round(v, 2)
    if isinstance(v, (list, tuple)):
        return [rnd(x) for x in v]
    if isinstance(v, dict):
        return {k: rnd(x) for k, x in v.items()}
    return v


def plain(text):
    """'turned -90 deg' -> 'turned right 90°', 'moving +0.50 m' -> 'moving 0.50 m' (for the log)."""
    text = re.sub(r"([+-])(\d+) deg", lambda m: f"{'left' if m[1] == '+' else 'right'} {m[2]}°", str(text))
    return re.sub(r"(mov\w+) ([+-])", lambda m: m[1] + (" back " if m[2] == "-" else " "), text)


def spawn_point(named: dict, spawn: str = None) -> dict:
    """--spawn: a name from scene.json, or "x,y" / "x,y,yaw_degrees". None = the first named point."""
    if spawn and "," in spawn:
        x, y, *yaw = [float(v) for v in spawn.split(",")]
        return {"x": x, "y": y, "yaw": math.radians(yaw[0]) if yaw else 0.0}
    return named[spawn or next(iter(named))]


class SimNode(Node):
    def __init__(self, a):
        super().__init__("arena_sim")
        self.a = a
        meta = json.load(open(os.path.join(a.scene, "scene.json"), encoding="utf-8"))
        self.meta = meta
        self.model = mujoco.MjModel.from_xml_path(os.path.join(a.scene, "scene.xml"))
        self.model.cam_fovy[self.model.camera("front").id] = CAM_FOV      # also for scenes converted earlier
        self.data = mujoco.MjData(self.model)
        self.dt = float(self.model.opt.timestep)
        self.substeps = int(round(1.0 / CONTROL_HZ / self.dt))
        sp = spawn_point(meta["spawn_points"], a.spawn)
        self.data.qpos[:3] = [sp["x"], sp["y"], sp["yaw"]]
        mujoco.mj_forward(self.model, self.data)
        self.rover = self.model.body("rover").id
        self.shake_q = [0.0, 0.0, 0.0]
        m = self.model                                   # dofs of the rover and its wheels (they come first)
        self.rover_nv = 1 + max(m.jnt_dofadr[j] for j in range(m.njnt)
                                if m.body_rootid[m.jnt_bodyid[j]] == m.body_rootid[self.rover])
        self.balls = []                                  # (ball qpos adr, ball dof adr, slide x dof, slide y dof, radius)
        for j in range(m.njnt):
            if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_BALL:
                b = m.jnt_bodyid[j]
                sl = [k for k in range(m.njnt) if m.jnt_bodyid[k] == b and m.jnt_type[k] == mujoco.mjtJoint.mjJNT_SLIDE]
                g = next(k for k in range(m.ngeom) if m.geom_bodyid[k] == b and m.geom_type[k] == mujoco.mjtGeom.mjGEOM_SPHERE)
                self.balls.append((m.jnt_qposadr[j], m.jnt_dofadr[j], m.jnt_dofadr[sl[0]], m.jnt_dofadr[sl[1]], float(m.geom_size[g][0])))
        self.movable = np.array([m.body(int(m.body_rootid[m.geom_bodyid[k]])).name.startswith("obj") for k in range(m.ngeom)])
        self.rover_geoms = {g for g in range(self.model.ngeom) if self.model.geom_bodyid[g] == self.rover}
        self.cam_id = self.model.camera("front").id
        self.cam_far = float(m.vis.map.zfar * m.stat.extent)   # far clip plane, m (scene.xml <map zfar> x <statistic extent>)
        self.name = "participant"

        # run folder
        self.run_dir = os.path.abspath(a.out or os.path.join(ROOT, "output", "sandbox_" + time.strftime("%Y%m%d_%H%M%S")))
        self.agent_dir = os.path.join(self.run_dir, "participant", "agent")
        os.makedirs(self.agent_dir, exist_ok=True)
        self.map_dir = os.path.join(self.agent_dir, "map")
        shutil.copytree(os.path.join(a.scene, "map"), self.map_dir, dirs_exist_ok=True)
        self.raw_map = RawMap.load(self.map_dir)
        self.nav = Navigator(Planner(self.raw_map), MAX_LINEAR, MAX_ANGULAR, speed=0.45)
        self.route = []                # places still to visit after this one (Ctrl+click on the web map)
        self.log_f = open(os.path.join(self.run_dir, "participant", "log.jsonl"), "w", encoding="utf-8", buffering=1)
        self.tools_f = open(os.path.join(self.run_dir, "participant", "tools.jsonl"), "w", encoding="utf-8")
        shutil.copyfile(os.path.join(a.scene, "scene.json"), os.path.join(self.run_dir, "scene_ground_truth.json"))

        # renderers (created lazily in the sim thread: OpenGL context)
        self.cam_r = self.view_r = None
        self.view = {"azimuth": 215.0, "elevation": -12.0, "distance": 0.9}   # chase camera, offsets from the robot heading

        # state
        self.step_i = 0
        self.agent_ready, self.acked = False, -1   # --wait-agent
        self.sim_time = 0.0
        self.cmd = [0.0, 0.0]          # ramped (v, w)
        self.target = [0.0, 0.0]
        self.manual_until = 0.0
        self.task = a.task
        self.human_inbox = []
        self.look_pending, self.look_ready_at, self.look_error = False, 0.0, None
        self.look_frame = None         # (depth, eye, R) of the last photo
        self.photo_t = None
        self.pixel_queries = None
        self.finished = False
        self.still_ticks = 0
        self.bump = False
        self.bumped, self.bump_pose, self.hit_side = "", None, ""   # "front" / "back" until the robot has left that spot
        self.collisions = 0
        self.distance, self.last_xy = 0.0, None
        self.reports, self.human_log = [], []
        self.usage = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "latency_s": 0.0, "models": []}
        self.nav_call, self.nav_seen = None, ("idle", None)
        self.view_t = 0.0              # last time the user orbited the 3D view (the chase camera then holds still)

        # ROS
        self.pub_clock = self.create_publisher(Clock, "/clock", 10)
        self.pub_odom = self.create_publisher(Odometry, "/odom", 10)
        self.pub_state = self.create_publisher(String, "/arena/state", 10)
        self.pub_info = self.create_publisher(String, "/arena/info", LATCHED)
        self.pub_map = self.create_publisher(OccupancyGrid, "/map", LATCHED)
        self.pub_rgb = self.create_publisher(Image, "/camera/image_raw", 5)
        self.pub_live_cam = self.create_publisher(CompressedImage, "/arena/live/camera", 2)
        self.pub_live_view = self.create_publisher(CompressedImage, "/arena/live/view", 2)
        self.tf = TransformBroadcaster(self)
        self.create_subscription(Twist, "/cmd_vel", self.on_twist, 10)
        self.create_subscription(String, "/arena/action", self.on_action, 10)
        self.create_subscription(String, "/arena/chat", lambda m: self.human_inbox.append(m.data[:1000]), 10)
        self.create_subscription(String, "/arena/ui", self.on_ui, 10)
        self.create_subscription(String, "/arena/view_cmd", self.on_view_cmd, 10)
        self.publish_map_and_info()

    # ------------------------------------------------------------------ info / map
    def publish_map_and_info(self):
        m = self.raw_map
        g = OccupancyGrid()
        g.header.frame_id = "map"
        g.info.resolution = m.res
        g.info.height, g.info.width = m.occ.shape
        g.info.origin.position.x, g.info.origin.position.y = m.origin
        g.info.origin.orientation.w = 1.0
        g.data = np.where(m.occ, 100, np.where(m.known, 0, -1)).astype(np.int8).ravel().tolist()
        self.pub_map.publish(g)
        hfov = math.degrees(2 * math.atan(math.tan(math.radians(CAM_FOV) / 2) * CAM_W / CAM_H))
        self.info = {"robot_name": self.name, "agent_dir": self.agent_dir, "control_hz": CONTROL_HZ,
                     "look_cooldown_s": self.a.look_cooldown,
                     "camera": {"width": CAM_W, "height": CAM_H, "fov_deg": CAM_FOV, "hfov_deg": round(hfov, 1)},
                     "max_linear": MAX_LINEAR, "max_angular": MAX_ANGULAR, "mode": "lockstep" if self.a.wait_agent else "realtime",
                     "map_dir": self.map_dir, "go_to": True, "seed": self.a.seed, "task": self.task,
                     "scene": self.meta["name"], "run_dir": self.run_dir,
                     "map_res": m.res, "map_origin": [float(m.origin[0]), float(m.origin[1])]}
        self.pub_info.publish(jstr(self.info))

    # ------------------------------------------------------------------ inputs
    def on_twist(self, m: Twist):
        lin, ang = float(m.linear.x), float(m.angular.z)
        if abs(lin) < 1e-6 and abs(ang) < 1e-6:
            if self.manual_until:
                self.manual_until = 0.0
                self.set_velocity(0.0, 0.0)
            return
        if not self.manual_until:
            self.nav.cancel()
            self.route = []
        self.manual_until = time.perf_counter() + 0.6
        self.set_velocity(lin, ang)

    def on_ui(self, m: String):
        try:
            self._on_ui(json.loads(m.data))
        except (ValueError, TypeError, KeyError, IndexError, AttributeError) as e:
            print(f"[robot] bad /arena/ui message ignored: {e}", flush=True)

    def _on_ui(self, j):
        if "goto" in j:
            x, y = float(j["goto"][0]), float(j["goto"][1])
            self.manual_until = 0.0
            if j.get("add") and self.nav.state == "driving":          # Ctrl+click: after the places before it
                self.route.append((x, y))
                self.tool("go_to", f"[{x:.2f}, {y:.2f}]", "queued")
                return
            self.route = []
            self.nav.go((x, y), self.pose())
            self.tool("go_to", f"[{x:.2f}, {y:.2f}]", "map click")
        elif "halt" in j:
            self.manual_until, self.route = 0.0, []
            self.nav.stop()
            self.set_velocity(0.0, 0.0)
            if j["halt"] == "quiet":                  # the web page swaps the agent: nothing to tell it
                return
            self.tool("cancel", "(map right click)", "stopped")
            self.human_inbox.append("Stop (map right click).")

    def on_view_cmd(self, m: String):
        try:
            j = json.loads(m.data)
            self.view["azimuth"] = float(j.get("azimuth", self.view["azimuth"])) % 360
            self.view["elevation"] = max(-89.0, min(-3.0, float(j.get("elevation", self.view["elevation"]))))
            self.view["distance"] = max(0.5, min(15.0, float(j.get("distance", self.view["distance"]))))
            if "azimuth" in j or "elevation" in j:
                self.view_t = time.perf_counter()
        except (ValueError, TypeError, AttributeError):
            pass

    def on_action(self, m: String):
        """One Action from the brain: velocities hold until the next one, the rest is a one-off order."""
        try:
            a = json.loads(m.data)
            if isinstance(a, dict):
                if a.pop("ready", False):
                    self.agent_ready = True
                self.acked = max(self.acked, a.pop("step", -1))
                if a:                                  # (only a step number: "nothing to do", keep going)
                    self._on_action(a)
        except (ValueError, TypeError, KeyError, IndexError, AttributeError) as e:
            self.tool("error", "bad action ignored", str(e)[:200])

    def _on_action(self, a):
        if self.finished:
            return
        if a.get("finish"):
            ans = a["finish"]
            a["report"] = {"done": True, **(ans if isinstance(ans, dict) else {} if ans is True else {"answer": str(ans)[:500]})}
            a["linear"] = a["angular"] = 0.0
            self.finished = True
            self.nav.stop()
        lin, ang = float(a.get("linear") or 0.0), float(a.get("angular") or 0.0)
        auto = self.nav.state in ("driving", "turning", "moving")
        if not self.manual_until and (lin or ang or not auto):    # a zero Action must not stop a running go_to
            self.set_velocity(lin, ang)
        if a.get("look"):
            if self.sim_time + 1e-6 >= self.look_ready_at:
                self.look_pending = True
                self.look_ready_at = self.sim_time + self.a.look_cooldown
                self.tool("look", "", "photo comes with the next obs")
            else:
                self.look_error = f"look refused: camera ready in {self.look_ready_at - self.sim_time:.1f} s"
                self.tool("look", "", self.look_error)
        if a.get("pixel_to_map"):
            q = a["pixel_to_map"]
            self.pixel_queries = list(q[:20]) if isinstance(q, list) else [q]   # a bad entry gets an error answer
        if isinstance(a.get("usage"), dict):
            self.add_usage(a["usage"])
        if not self.manual_until:
            nav, pose = self.nav, self.pose()
            before = (nav.state, nav.target)
            if a.get("cancel"):
                nav.stop()
                self.set_velocity(0.0, 0.0)
                self.tool("cancel", "", nav.text)
            elif a.get("go_to") is not None:
                nav.go(a["go_to"], pose)
                if (nav.state, nav.target) != before:
                    self.nav_call = ("go_to", a["go_to"])
            elif a.get("turn"):
                nav.turn(a["turn"], pose)
                self.nav_call = ("turn", a["turn"])
            elif a.get("move"):
                nav.move(a["move"], pose)
                self.nav_call = ("move", a["move"])
            elif a.get("linear") or a.get("angular"):
                nav.cancel()
            self.nav_seen = (nav.state, nav.target)
        if a.get("report"):
            self.tool("finish" if a.get("finish") else "report", a["report"], "")
            self.reports.append({"time": self.sim_time, "gt_pose": self.pose(), "report": a["report"]})

    def add_usage(self, u):
        t = self.usage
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

    def tool(self, name, args, result):
        args = rnd(args)
        self.tools_f.write(json.dumps({"t": round(self.sim_time, 1), "tool": name, "args": args, "result": result},
                                      default=str) + "\n")
        self.tools_f.flush()
        a = json.dumps(args, default=str) if not isinstance(args, str) else args
        # the log people read: short plain lines (full details are in tools.jsonl)
        if name == "finish":
            print(f"[robot] says: {args.get('answer', 'done')}", flush=True)
        elif "blocked" in str(result):
            print(f"[robot] failed: {plain(result).replace('blocked: ', '')}", flush=True)
        elif name == "result":                    # success needs no second line
            if "in the way" in str(result):
                print(f"[robot] {plain(result)}", flush=True)
        elif name in ("move", "turn", "go_to") and result != "map click":
            print(f"[robot] tool: {plain(result)}", flush=True)
        elif name == "go_to":
            print(f"[robot] tool: go to {a} (map click)", flush=True)
        elif name == "cancel" and args:
            print(f"[robot] tool: {result}", flush=True)
        elif name not in ("look", "cancel", "pixel_to_map"):    # routine steps are not shown
            print(f"[robot] tool: {name} {a} {result}".rstrip(), flush=True)

    # ------------------------------------------------------------------ robot
    def pose(self):
        q = self.data.qpos
        return (float(q[0]), float(q[1]), math.atan2(math.sin(q[2]), math.cos(q[2])))

    def set_velocity(self, lin, ang):
        self.target = [float(np.clip(lin, -MAX_LINEAR, MAX_LINEAR)), float(np.clip(ang, -MAX_ANGULAR, MAX_ANGULAR))]

    def physics(self, n):
        """n physics steps: ramp the command, drive the three velocity actuators, step MuJoCo."""
        d = self.data
        for k in range(n):
            (v, w), (tv, tw) = self.cmd, self.target
            al = (BRAKE_LINEAR if abs(tv) < abs(v) or tv * v < 0 else ACC_LINEAR) * self.dt
            aa = (BRAKE_ANGULAR if abs(tw) < abs(w) or tw * w < 0 else ACC_ANGULAR) * self.dt
            v += min(max(tv - v, -al), al)
            w += min(max(tw - w, -aa), aa)
            self.cmd = [v, w]
            yaw = d.qpos[2]
            d.ctrl[0], d.ctrl[1], d.ctrl[2] = v * math.cos(yaw), v * math.sin(yaw), w
            mujoco.mj_step(self.model, d)
            if d.qpos.shape[0] > 6:                      # look-only joints (shake, wheels): contacts must never move them
                d.qpos[3:6] = self.shake_q
                d.qvel[3:self.rover_nv] = 0.0
            if k % 5 == 0 and not self.bump:
                side = self.bump_side()
                self.bump, self.hit_side = bool(side), side or self.hit_side
        self.sim_time += n * self.dt
        self.spin_wheels(n * self.dt)
        self.roll_balls(n * self.dt)

    def roll_balls(self, dt):
        """No gravity in this sim, so nothing makes a ball roll: turn it by the distance it slid (no slipping)."""
        d = self.data
        for qa, da, dx, dy, r in self.balls:
            vx, vy = d.qvel[dx], d.qvel[dy]
            sp = math.hypot(vx, vy)
            d.qvel[da:da + 3] = 0.0
            if sp < 1e-4:
                continue
            dq = np.zeros(4)
            mujoco.mju_axisAngle2Quat(dq, np.array([-vy / sp, vx / sp, 0.0]), sp * dt / r)
            q = np.zeros(4)
            mujoco.mju_mulQuat(q, dq, d.qpos[qa:qa + 4])
            mujoco.mju_normalize4(q)
            d.qpos[qa:qa + 4] = q

    def scan_objects(self, pose):
        """Lidar-like: 360 rays at 6 cm height; points that hit a movable object (not on the scanned plan) are shown
        as blue points on the web map and on the AI's map, only while the lidar sees them."""
        if not self.movable.any():
            return []
        n = 240
        a = pose[2] + np.linspace(-math.pi, math.pi, n, endpoint=False)
        vec = np.c_[np.cos(a), np.sin(a), np.zeros(n)].ravel()
        geomid, dist = np.zeros(n, np.int32), np.zeros(n)
        grp = np.array([0, 0, 0, 1, 0, 0], np.uint8)
        mujoco.mj_multiRay(self.model, self.data, np.array([pose[0], pose[1], 0.06]), vec, grp, 1, self.rover,
                           geomid, dist, None, n, 8.0)
        hit = (geomid >= 0) & (dist > 0)
        hit[hit] = self.movable[geomid[hit]]
        return [[round(pose[0] + dist[i] * math.cos(a[i]), 2), round(pose[1] + dist[i] * math.sin(a[i]), 2)] for i in np.flatnonzero(hit)]

    def spin_wheels(self, dt):
        """Wheels are for looks: turn them by the distance each side travels."""
        nw = 4 if self.model.nq >= 10 else 0
        if nw <= 0:
            return
        yaw = self.data.qpos[2]                  # the real motion, not the command: pushing a wall must not spin or shake
        v = float(self.data.qvel[0] * math.cos(yaw) + self.data.qvel[1] * math.sin(yaw))
        w = float(self.data.qvel[2])
        if abs(v) < 0.01 and abs(w) < 0.02:
            v = w = 0.0
        if not hasattr(self, "wheel_ang"):
            self.wheel_ang = np.zeros(nw)
            self.wheel_side = np.array([1.0 if self.model.body_pos[self.model.joint(f"wheel{i}").bodyid[0]][1] > 0 else -1.0
                                        for i in range(nw)])
        self.wheel_ang += (v - w * 0.0627 * self.wheel_side) / 0.04 * dt
        self.data.qpos[6:6 + nw] = self.wheel_ang
        self.shake(v, w)

    def shake(self, v, w):
        """Small bumps while driving (looks only, set straight into the joints): body and camera wobble like a real rover."""
        s = min(1.0, abs(v) / MAX_LINEAR + 0.4 * abs(w) / MAX_ANGULAR)
        t = self.sim_time
        n1 = math.sin(41 * t) + 0.6 * math.sin(23 * t + 1.0) + 0.3 * math.sin(97 * t + 2.0)
        n2 = math.sin(31 * t + 0.5) + 0.7 * math.sin(17 * t + 2.0)
        n3 = math.sin(27 * t + 1.5) + 0.5 * math.sin(53 * t)
        q = self.data.qpos
        self.shake_q = [0.00048 * s * n1, 0.0032 * s * n2, 0.004 * s * n3]
        q[3:6] = self.shake_q

    def latch_bump(self, pose) -> str:
        """The bump sensor, remembered while the robot is still where it bumped (it stops there to think)."""
        if self.bump:
            self.bumped, self.bump_pose = self.hit_side, pose
        elif self.bumped and (math.dist(pose[:2], self.bump_pose[:2]) > 0.1
                              or abs(math.remainder(pose[2] - self.bump_pose[2], math.tau)) > 0.35):
            self.bumped = ""
        return self.bumped

    def bump_side(self) -> str:
        """Which end of the robot touches something: "front", "back" or "" (nothing)."""
        d, rg = self.data, self.rover_geoms
        x, y, yaw = self.pose()
        for i in range(d.ncon):
            c = d.contact[i]
            if c.dist < 0.0 and (c.geom1 in rg or c.geom2 in rg):
                ahead = (c.pos[0] - x) * math.cos(yaw) + (c.pos[1] - y) * math.sin(yaw)
                return "front" if ahead >= 0 else "back"
        return ""

    def front_m(self) -> float:
        x, y, yaw = self.pose()
        c, s = math.cos(yaw), math.sin(yaw)
        best = FRONT_MAX
        mask = np.array([0, 0, 0, 1, 0, 0], np.uint8)
        gid = np.zeros(1, np.int32)
        for lat in (-0.15, 0.0, 0.15):
            o = np.array([x + c * FOOT_X1 - s * lat, y + s * FOOT_X1 + c * lat, 0.09])
            vec = np.array([c, s, 0.0])
            dist = mujoco.mj_ray(self.model, self.data, o, vec, mask, 1, self.rover, gid)
            if dist >= 0:
                best = min(best, dist)
        return round(best, 2)

    # ------------------------------------------------------------------ camera
    def render_cam(self, depth=True):
        if self.cam_r is None:
            self.cam_r = mujoco.Renderer(self.model, CAM_H, CAM_W)
        r = self.cam_r
        if not hasattr(self, "_cam_opt"):
            self._cam_opt = mujoco.MjvOption()
            self._cam_opt.geomgroup[:] = 0
            self._cam_opt.geomgroup[1] = 1       # the scene; the rover's own body (group 2) stays out of its camera
        opt = self._cam_opt
        r.update_scene(self.data, camera="front", scene_option=opt)
        r.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0      # clean images for the agent: no shadow-map speckle
        rgb = r.render().copy()
        if not depth:
            return rgb
        r.enable_depth_rendering()
        r.update_scene(self.data, camera="front", scene_option=opt)
        r.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
        depth = r.render().copy()
        r.disable_depth_rendering()
        depth[depth >= self.cam_far * 0.995] = self.cam_far
        eye = self.data.cam_xpos[self.cam_id].copy()
        R = self.data.cam_xmat[self.cam_id].reshape(3, 3).copy()
        return rgb, depth.astype(np.float32), eye, R

    def clear_view(self, x, y, az, el, dist):
        """Chase camera that is never behind a wall: if the wanted spot is blocked, swing round the rover to the
        nearest direction with a clear line (the swing is smoothed), else pull the camera in."""
        m, d = self.model, self.data
        if not hasattr(self, "_geomgrp"):
            self._geomgrp = np.zeros(6, np.uint8); self._geomgrp[1] = 1
            self._rover_body = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "rover")
            self._swing, self._reach = 0.0, dist
        gid = np.zeros(1, np.int32)
        look = np.array([x, y, 0.2])
        cel = math.cos(math.radians(el)); sel = math.sin(math.radians(el))

        def free(a):                     # three rays, the best one counts: a chair leg or door frame passing by
            best = 0.0                   # must not make the camera jump in for a moment (it looked like blinking)
            for off in (-4.0, 0.0, 4.0):
                f = np.array([cel * math.cos(math.radians(a + off)), cel * math.sin(math.radians(a + off)), sel])
                h = mujoco.mj_ray(m, d, look, -f, self._geomgrp, 1, self._rover_body, gid)
                best = max(best, dist if h < 0 else min(dist, max(0.0, h - 0.15)))
            return best

        if not hasattr(self, "_swing_to"):
            self._swing_to = 0.0
        busy = time.perf_counter() - self.view_t < 1.5
        if not busy:                     # not while the user orbits the camera: then it only moves in, never swings
            ok = lambda off: free(az + off) >= dist * 0.98
            if not ok(self._swing_to):                       # keep the current swing while it stays clear
                if ok(0.0):
                    self._swing_to = 0.0
                else:
                    for off in range(15, 181, 15):
                        hit = next((s * off for s in (1, -1) if ok(s * off)), None)
                        if hit is not None:
                            self._swing_to = float(hit)
                            break
            elif self._swing_to and ok(0.0):
                self._swing_to = 0.0                         # back behind the rover as soon as that is clear
        self._swing += (self._swing_to - self._swing) * 0.15
        want = free(az + self._swing)                        # pull in at once in front of a wall, ease back out
        self._reach = want if want < self._reach else self._reach + (want - self._reach) * 0.15
        return az + self._swing, max(0.3, min(dist, self._reach))

    def clear_lens(self, aim, az, el, dist):
        """Nothing right in front of the lens: a chair or door frame there fills the picture for a moment,
        which looks like a flash. Come closer until the way ahead is free."""
        pos, gid = np.zeros(3), np.zeros(1, np.int32)
        for _ in range(4):
            cel = math.cos(math.radians(el))
            fwd = np.array([cel * math.cos(math.radians(az)), cel * math.sin(math.radians(az)), math.sin(math.radians(el))])
            pos[:] = np.asarray(aim) - dist * fwd
            near = []
            for turn, tilt in ((0, 0), (-35, 0), (35, 0), (0, -22), (0, 22), (-35, -22), (35, -22)):
                a, e = math.radians(az + turn), math.radians(el + tilt)
                ray = np.array([math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)])
                h = mujoco.mj_ray(self.model, self.data, pos, ray, self._geomgrp, 1, self._rover_body, gid)
                if 0 <= h < 0.25:
                    near.append(h)
            if not near or dist <= 0.45:
                break
            dist = max(0.45, dist - max(near) - 0.1)
        return dist

    def render_view(self):
        if self.view_r is None:
            self.view_r = mujoco.Renderer(self.model, 405, 720)
        v = self.view
        x, y, yaw = self.pose()
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        now = time.perf_counter()                        # the view trails the turn a little (longer: it seems to keep turning)
        if getattr(self, "_cam_yaw", None) is None:
            self._cam_yaw, self._cam_t = yaw, now
        k = 1.0 - math.exp(-(now - self._cam_t) / 0.1)
        self._cam_t = now
        self._cam_yaw += math.atan2(math.sin(yaw - self._cam_yaw), math.cos(yaw - self._cam_yaw)) * k
        az, dist = self.clear_view(x, y, math.degrees(self._cam_yaw) + v["azimuth"], v["elevation"], v["distance"])
        cam.distance, cam.elevation, cam.azimuth = dist, v["elevation"], az
        a = math.radians(az)                             # aim ahead of and above the rover: it sits low in the frame
        cam.lookat[:] = [x + 0.18 * dist * math.cos(a), y + 0.18 * dist * math.sin(a), 0.09 + 0.06 * dist]
        cam.distance = dist = self.clear_lens(cam.lookat, az, v["elevation"], dist)
        if not hasattr(self, "_view_opt"):
            self._view_opt = mujoco.MjvOption()
            self._view_opt.geomgroup[:] = 0
            self._view_opt.geomgroup[1] = self._view_opt.geomgroup[2] = 1    # scene + rover body
        self.view_r.update_scene(self.data, cam, self._view_opt)
        return self.view_r.render()

    def lens(self, rgb):
        """A cheap webcam look for the live picture (agent photos stay clean): mild barrel distortion.
        Done with one PIL mesh warp (C code), a few ms."""
        H, W = rgb.shape[:2]
        if getattr(self, "_lens_hw", None) != (H, W):
            a, rmax2 = W / H, 0.25 * (W * W / H / H + 1.0)

            def src(px, py, k):                      # output pixel -> source pixel
                dx, dy = px / W - 0.5, py / H - 0.5
                f = (1.0 + k * ((dx * a) ** 2 + dy * dy)) / (1.0 + k * rmax2)
                return (0.5 + dx * f) * W, (0.5 + dy * f) * H
            nx, ny, k = 12, 7, 0.25
            self._lens_mesh = []
            for j in range(ny):
                for i in range(nx):
                    x0, x1 = W * i // nx, W * (i + 1) // nx
                    y0, y1 = H * j // ny, H * (j + 1) // ny
                    quad = src(x0, y0, k) + src(x0, y1, k) + src(x1, y1, k) + src(x1, y0, k)
                    self._lens_mesh.append(((x0, y0, x1, y1), quad))
            self._lens_hw = (H, W)
        return PILImage.fromarray(rgb).transform((W, H), PILImage.MESH, self._lens_mesh, resample=PILImage.BILINEAR)

    @staticmethod
    def jpeg(arr, q=80):
        b = io.BytesIO()
        (arr if isinstance(arr, PILImage.Image) else PILImage.fromarray(arr)).save(b, format="JPEG", quality=q)
        m = CompressedImage()
        m.format = "jpeg"
        m.data = b.getvalue()
        return m

    def publish_photo(self, rgb):
        m = Image()
        m.header.stamp = self.stamp(self.sim_time)
        m.header.frame_id = "camera"
        m.height, m.width, m.encoding, m.step = CAM_H, CAM_W, "rgb8", CAM_W * 3
        m.data = rgb.tobytes()
        self.pub_rgb.publish(m)

    @staticmethod
    def stamp(t):
        from builtin_interfaces.msg import Time
        return Time(sec=int(t), nanosec=int((t % 1) * 1e9))

    def pixels_to_map(self):
        qs = self.pixel_queries
        if self.look_frame is None:
            return [{"uv": q, "error": "no photo yet: send look first"} for q in qs]
        depth, eye, R = self.look_frame
        H, W = depth.shape
        f = (H / 2) / math.tan(math.radians(CAM_FOV) / 2)
        out = []
        for q in qs[:20]:
            try:
                u, v = float(q[0]), float(q[1])
            except (TypeError, ValueError, IndexError):
                out.append({"uv": q, "error": "use [u, v]: column, row in pixels"})
                continue
            if not (0 <= u < W and 0 <= v < H):
                out.append({"uv": [u, v], "error": f"outside the {W}x{H} photo"})
                continue
            d = float(depth[int(v), int(u)])
            if d >= self.cam_far * 0.99:
                out.append({"uv": [u, v], "error": "nothing there (too far)"})
                continue
            pc = np.array([(u + 0.5 - W / 2) / f * d, -(v + 0.5 - H / 2) / f * d, -d])
            pt = eye + R @ pc
            out.append({"uv": [u, v], "xy": [round(pt[0], 2), round(pt[1], 2)], "z": round(pt[2], 2),
                        "dist_m": round(float(np.hypot(pt[0] - eye[0], pt[1] - eye[1])), 2)})
        return out

    # ------------------------------------------------------------------ control tick
    def control_tick(self):
        now = time.perf_counter()
        if self.manual_until and now > self.manual_until:
            self.manual_until = 0.0
            self.set_velocity(0.0, 0.0)
        if self.finished and self.human_inbox:
            self.finished = False
        pose = self.pose()
        # photo
        photo = None
        if self.look_pending and not self.finished:
            rgb, depth, eye, R = self.render_cam()
            self.look_frame = (depth, eye, R)
            self.photo_t = round(self.sim_time, 3)
            self.publish_photo(rgb)
            photo = True
            self.look_pending = False
        # pixels
        pixels = []
        if self.pixel_queries:
            pixels = self.pixels_to_map()
            res = [p.get("error") or [round(float(v), 2) for v in p["xy"]] + [round(p.get("dist_m") or 0, 1)]
                   if (p.get("xy") or p.get("error")) else None for p in pixels]
            self.tool("pixel_to_map", f"{len(self.pixel_queries)} px", f"first [x, y, dist_m] = {res[0] if res else None}")
        self.pixel_queries = None
        # bookkeeping
        front = self.front_m()
        human = []
        for t in self.human_inbox:
            if t:
                human.append({"t": round(self.sim_time, 1), "text": t})
                print(f"[robot] human: {t}", flush=True)
        self.human_inbox = []
        self.human_log += human
        v_lin = float(self.data.qvel[0] * math.cos(pose[2]) + self.data.qvel[1] * math.sin(pose[2]))
        v_ang = float(self.data.qvel[2])
        motion = self.motion(v_lin, v_ang, front)
        hits = self.scan_objects(pose)                        # blue points on both maps
        state = {"step": self.step_i, "time": round(self.sim_time, 3), "pose": [round(p, 4) for p in pose],
                 "motion": motion, "front_m": front, "collided": self.bump, "bumped": self.latch_bump(pose), "scan": hits, "task": self.task,
                 "nav": self.nav.status(), "unreachable": self.nav.unreachable, "human": human,
                 "pixels": pixels, "photo_t": self.photo_t if photo else None,
                 "look": {"ready_in_s": math.ceil(max(0.0, self.look_ready_at - self.sim_time - 1e-6) * 100) / 100,
                          "error": self.look_error},
                 "finished": self.finished}
        self.look_error = None
        nv = self.nav
        if nv.path and nv.target is not None:
            state["ui"] = {"nav_path": [[round(pose[0], 2), round(pose[1], 2)]] + [[round(a, 2), round(b, 2)] for a, b in nv.path],
                           "nav_target": [round(nv.target[0], 2), round(nv.target[1], 2)],
                           "route": self.route}
        self.nav.pl and self.nav.pl.set_seen(hits, self.sim_time)   # go_to plans around them
        self.pub_state.publish(jstr(state))
        self.publish_pose(pose, v_lin, v_ang)
        self.log_tick(pose, state)
        # navigation drives the robot between brain messages
        if not self.manual_until:
            cmd = nv.step(pose)
            now_s = (nv.state, nv.target)
            if self.nav_call:
                self.tool(*self.nav_call, nv.text)
                self.nav_call = None
            elif now_s != self.nav_seen and now_s[0] in ("reached", "blocked"):
                self.tool("result", nv.cmd or "", nv.text)
            self.nav_seen = now_s
            if self.route and nv.state != "driving":             # there: on to the next one (a failure ends it)
                if nv.state == "reached":
                    nv.go(self.route.pop(0), self.pose())
                else:
                    self.route = []
            if cmd is not None:
                self.set_velocity(*cmd)
        self.bump = False
        self.step_i += 1

    def motion(self, v, w, front):
        nav = self.nav
        auto = nav.state in ("driving", "turning", "moving")
        cl, ca = self.target
        manual = not auto and (abs(cl) > 1e-3 or abs(ca) > 1e-3)
        if (auto or manual) and abs(v) < 0.02 and abs(w) < 0.05:
            self.still_ticks += 1
        else:
            self.still_ticks = 0
        if self.still_ticks >= CONTROL_HZ:
            st = "stuck"
        elif auto:
            st = nav.state
        elif manual:
            st = "manual"
        elif nav.state in ("reached", "blocked"):
            st = nav.state
        else:
            st = "idle"
        if auto or nav.state in ("reached", "blocked"):
            cmd = nav.cmd
        elif manual:
            cmd = f"linear {cl:+.2f} angular {ca:+.2f}"
        else:
            cmd = None
        rem = nav.remaining if auto else None
        return {"state": st, "cmd": cmd, "v": round(v, 2), "w": round(w, 2),
                "remaining": None if rem is None else round(rem, 2), "front_m": front, "bump": self.bump}

    def publish_pose(self, pose, v, w):
        t = self.stamp(self.sim_time)
        c = Clock()
        c.clock = t
        self.pub_clock.publish(c)
        tf = TransformStamped()
        tf.header.stamp, tf.header.frame_id, tf.child_frame_id = t, "map", "base_link"
        tf.transform.translation.x, tf.transform.translation.y = pose[0], pose[1]
        tf.transform.rotation.z, tf.transform.rotation.w = math.sin(pose[2] / 2), math.cos(pose[2] / 2)
        self.tf.sendTransform(tf)
        o = Odometry()
        o.header.stamp, o.header.frame_id, o.child_frame_id = t, "map", "base_link"
        o.pose.pose.position.x, o.pose.pose.position.y = pose[0], pose[1]
        o.pose.pose.orientation.z, o.pose.pose.orientation.w = tf.transform.rotation.z, tf.transform.rotation.w
        o.twist.twist.linear.x, o.twist.twist.angular.z = v, w
        self.pub_odom.publish(o)

    def log_tick(self, pose, state):
        if self.last_xy is not None:
            self.distance += math.hypot(pose[0] - self.last_xy[0], pose[1] - self.last_xy[1])
        self.last_xy = pose[:2]
        self.collisions += int(self.bump)
        rec = {"step": self.step_i, "t": round(self.sim_time, 3), "gt_pose": [round(p, 3) for p in pose],
               "cmd": [round(self.target[0], 3), round(self.target[1], 3)], "collided": self.bump,
               "nav": self.nav.state}
        if "ui" in state:
            rec["nav_path"], rec["nav_target"] = state["ui"]["nav_path"], state["ui"]["nav_target"]
        if state["human"]:
            rec["human"] = state["human"]
        self.log_f.write(json.dumps(rec) + "\n")

    def live_views(self):
        """Continuous pictures for the web UI, only while someone is subscribed."""
        if self.pub_live_view.get_subscription_count():
            self.pub_live_view.publish(self.jpeg(self.render_view()))
        if self.pub_live_cam.get_subscription_count():
            self.pub_live_cam.publish(self.jpeg(self.lens(self.render_cam(depth=False))))

    # ------------------------------------------------------------------ run
    def read_messages(self):
        for _ in range(20):          # spin_once handles ONE message: drain the queue, or a held key lags behind
            rclpy.spin_once(self, timeout_sec=0)

    def wait_for(self, done) -> float:
        """--wait-agent: simulated time stands still until done(). Returns the seconds waited."""
        t0 = time.perf_counter()
        while not done():
            rclpy.spin_once(self, timeout_sec=0.05)
            if time.perf_counter() - t0 > AGENT_TIMEOUT:
                self.tool("error", "no answer from the agent", f"waited {AGENT_TIMEOUT:.0f} s, going on")
                break
        return time.perf_counter() - t0

    def run(self):
        if self.a.wait_agent:
            self.wait_for(lambda: self.agent_ready)
        wall0 = start = time.perf_counter()
        ticks = int(self.a.duration * CONTROL_HZ)
        for _ in range(ticks):
            self.read_messages()
            self.control_tick()
            if self.a.wait_agent:                        # the AI thinks while the world stands still
                wall0 += self.wait_for(lambda step=self.step_i - 1: self.acked >= step)
            for k in range(LIVE_SLICES):                 # several slices per tick: smoother live pictures
                n = self.substeps // LIVE_SLICES + (1 if k < self.substeps % LIVE_SLICES else 0)
                self.physics(n)
                self.read_messages()
                lag = self.sim_time - (time.perf_counter() - wall0)
                if self.a.fast or lag > -0.03:           # behind real time: skip the pictures, never the physics
                    self.live_views()
                    lag = self.sim_time - (time.perf_counter() - wall0)
                if not self.a.fast and lag > 0:
                    time.sleep(lag)
            if self.a.stop_when_finished and self.finished:
                break
        return self.summary(time.perf_counter() - start)

    def summary(self, wall):
        s = {"run_dir": self.run_dir, "mode": self.info["mode"], "scene": self.meta["name"],
             "sim_seconds": round(self.sim_time, 2), "wall_seconds": round(wall, 2),
             "realtime_factor": round(self.sim_time / max(wall, 1e-6), 3),
             "robots": {self.name: {"distance_m": round(self.distance, 2), "collision_ticks": self.collisions,
                                    "final_pose": [round(v, 2) for v in self.pose()], "llm_usage": self.usage,
                                    "finished": self.finished, "human": self.human_log}},
             "reports": self.reports}
        with open(os.path.join(self.run_dir, "summary.json"), "w", encoding="utf-8") as f:
            json.dump(s, f, indent=2, default=str)
        return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", default="build/scenes/office", help="scene package made by tools/world_to_mjcf.py")
    ap.add_argument("--spawn")
    ap.add_argument("--task", default="")    # empty: the agent waits for the human's chat message
    ap.add_argument("--duration", type=float, default=3600.0, help="simulated seconds")
    ap.add_argument("--out", help="run folder (default output/sandbox_<time>)")
    ap.add_argument("--look-cooldown", type=float, default=5.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fast", action="store_true", help="do not wait for the wall clock (tests)")
    ap.add_argument("--wait-agent", action="store_true", help="stop the world while the agent thinks (fair scoring)")
    ap.add_argument("--stop-when-finished", action="store_true")
    a = ap.parse_args()
    if not os.path.isabs(a.scene):
        a.scene = os.path.join(ROOT, a.scene)
    rclpy.init()
    node = SimNode(a)
    print(f"Arena running, output -> {node.run_dir}", flush=True)
    wall0 = time.perf_counter()
    try:
        print(json.dumps(node.run(), indent=1, default=str)[:600])
    except KeyboardInterrupt:
        node.summary(time.perf_counter() - wall0)
    finally:
        node.log_f.close()
        node.tools_f.close()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
