"""
Run an arena agent (agents/<name>/agent.py, a BaseAgent with act(obs) -> Action) as a ROS 2 node.

    python -m arena.agent_node agents/my_agent/agent.py [--config '{"key": "value"}']

The node subscribes to /arena/info, /arena/state, /camera/image_raw, /camera/depth and publishes
/arena/action (JSON of arena.agent_api.Action). act() runs in its own thread: while the agent thinks, newer states
are merged (human messages are kept, the latest photo and pixel answers win), and the robot keeps its last command.

You do not have to use this adapter: any ROS 2 node that reads the topics listed in arena/sim_node.py and writes
/arena/action (or /cmd_vel) is a valid agent. This one just keeps the simple act(obs) style.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
import traceback

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image
from std_msgs.msg import String

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from arena.mapview import open_map
from arena.agent_api import Observation                       # noqa: E402
from arena.brain import load_agent                            # noqa: E402

LATCHED = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE)


def img_to_np(m: Image):
    if m.encoding == "32FC1":
        return np.frombuffer(bytes(m.data), np.float32).reshape(m.height, m.width).copy()
    return np.frombuffer(bytes(m.data), np.uint8).reshape(m.height, m.width, 3).copy()


class AgentNode(Node):
    def __init__(self, agent_path, config):
        super().__init__("arena_agent")
        self.agent_path, self.config = agent_path, config
        self.agent = None
        self.lock = threading.Condition()
        self.pending = None          # merged Observation waiting for the agent
        self.photos = {}             # stamp (sim s, rounded) -> [rgb, depth]
        self.parked = []             # states waiting for their photo
        self.ready = False
        self.pub = self.create_publisher(String, "/arena/action", 10)
        self.create_subscription(String, "/arena/info", self.on_info, LATCHED)
        self.create_subscription(String, "/arena/state", self.on_state, 10)
        self.create_subscription(Image, "/camera/image_raw", lambda m: self.on_img(m, 0), 5)
        self.create_subscription(Image, "/camera/depth", lambda m: self.on_img(m, 1), 5)
        threading.Thread(target=self.worker, daemon=True).start()

    # ---- ROS side
    def on_info(self, m: String):
        if self.ready:
            return
        info = json.loads(m.data)
        try:
            self.agent = load_agent(self.agent_path, self.config)
            self.view = open_map(info.get("map_dir"))
            self.agent.reset(info)
        except Exception:
            traceback.print_exc()
            raise SystemExit(1)
        self.ready = True
        self.get_logger().info(f"agent {os.path.basename(os.path.dirname(self.agent_path))} ready")

    @staticmethod
    def key(t):
        return None if t is None else round(float(t), 3)

    def on_img(self, m: Image, idx: int):
        k = self.key(m.header.stamp.sec + m.header.stamp.nanosec * 1e-9)
        self.photos.setdefault(k, [None, None])[idx] = img_to_np(m)
        for s in list(self.parked):
            self.try_state(s)
        for old in sorted(self.photos)[:-4]:
            self.photos.pop(old, None)

    def on_state(self, m: String):
        if not self.ready:
            return
        s = json.loads(m.data)
        if s.get("photo_t") is not None:
            self.parked.append(s)
            self.try_state(s)
        else:
            self.deliver(s, None, None)

    def try_state(self, s):
        p = self.photos.get(self.key(s["photo_t"]))
        if p and p[0] is not None and p[1] is not None and s in self.parked:
            self.parked.remove(s)
            self.deliver(s, p[0], p[1])
        elif len(self.parked) > 5 and s in self.parked:       # a photo got lost: do not wait for it
            self.parked.remove(s)
            self.deliver(s, None, None)

    def deliver(self, s, rgb, depth):
        o = Observation(step=s["step"], time=s["time"], rgb=rgb, depth=depth, collided=bool(s["collided"]),
                        task=s.get("task", ""), pose=tuple(s["pose"]), nav=s.get("nav") or {},
                        front_m=s.get("front_m"), visited=[tuple(p) for p in s.get("visited", [])],
                        seen=[tuple(p) for p in s.get("seen", [])], motion=s.get("motion") or {},
                        pixels=s.get("pixels") or [], objects=[tuple(p) for p in s.get("objects", [])],
                        path=[tuple(p) for p in (s.get("ui") or {}).get("nav_path", [])],
                        look=s.get("look") or {}, human=s.get("human") or [])
        with self.lock:
            p = self.pending
            if p is not None:                      # the agent is still busy: merge, do not lose anything
                o.human = p.human + o.human
                if o.rgb is None:
                    o.rgb, o.depth = p.rgb, p.depth
                if not o.pixels:
                    o.pixels = p.pixels
                o.collided = o.collided or p.collided
            self.pending = o
            self.lock.notify()

    # ---- agent thread
    def worker(self):
        while True:
            with self.lock:
                while self.pending is None:
                    self.lock.wait()
                o, self.pending = self.pending, None
            try:
                if self.view:
                    o.map = self.view.draw(o.pose, o.visited, o.objects, o.path)
                act = self.agent.act(o)
                if self.view and getattr(act, "map_click", None):     # a click on the map picture
                    act.go_to, act.map_click = self.view.world(*act.map_click[:2]), None
            except Exception:
                traceback.print_exc()
                continue
            if act is None:
                continue
            d = act.to_dict() if hasattr(act, "to_dict") else dict(act)
            self.pub.publish(String(data=json.dumps(d, default=str)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("agent", help="agent file, e.g. agents/my_agent/agent.py")
    ap.add_argument("--config", default="{}", help="JSON config for the agent")
    a = ap.parse_args()
    path = a.agent if os.path.isabs(a.agent) else os.path.join(ROOT, a.agent)
    rclpy.init()
    node = AgentNode(path, json.loads(a.config))
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node.agent is not None:
            try:
                node.agent.close()
            except Exception:
                traceback.print_exc()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
