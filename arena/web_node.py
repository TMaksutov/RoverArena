"""
Web UI as a ROS 2 node:  python -m arena.web_node   ->  http://localhost:8080

Pick a scene and an agent, press Start (this launches arena.sim_node and arena.agent_node as processes), then chat,
click the map to send the robot (right click stops), drive with the arrow keys. The page only talks to ROS topics
through this node: /arena/state, /arena/info, /arena/live/view, /arena/live/camera, /map in;
/arena/chat, /arena/ui, /cmd_vel, /arena/view_cmd out.
"""
from __future__ import annotations

import glob
import importlib.util
import json
import os
import re
import subprocess
import sys
import threading
import time
import urllib.request
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import rclpy
from geometry_msgs.msg import Twist
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import CompressedImage
from std_msgs.msg import String

from arena.llm import LOCAL_MODEL, LOCAL_URL, MODEL, is_local

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PAGE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "webui.html")
LLM_HOME = os.environ.get("LLM_HOME", "D:" + os.sep + "ai-models")      # llama.cpp and the model files


def models() -> dict:
    """The model menu: {id: label}. Local = the one quantization we use, if it is downloaded (see README)."""
    files = glob.glob(os.path.join(LLM_HOME, "Qwen3.5-4B", "Qwen3.5-4B-Q8_0.gguf")) if os.name == "nt" else []
    local = {}                                   # with the size of the file on disk, in GB
    for f in files:
        quant = os.path.basename(f)[len("Qwen3.5-4B-"):-5]
        local[quant] = f"{LOCAL_MODEL} {quant}, {os.path.getsize(f) / 1e9:.1f} GB"
    if is_local() and local:                     # OpenRouter is offered only to those who do not run the model here
        return local
    return {**local, "openrouter": "OpenRouter " + MODEL.split("/")[-1]}


def server(path: str):
    """GET from the local model server; None if it is not running or still loading."""
    url = os.environ.get("LLM_URL", LOCAL_URL).rstrip("/").removesuffix("/v1") + path
    try:
        return json.load(urllib.request.urlopen(url, timeout=1))
    except (OSError, ValueError):
        return None


def loaded() -> str:
    """Which quantization the local server has loaded ('' = none)."""
    reply = server("/v1/models")
    return os.path.basename(reply["data"][0]["id"])[len("Qwen3.5-4B-"):-5] if reply else ""


LATCHED = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE)


class Web(Node):
    def __init__(self):
        super().__init__("arena_web")
        self.info = self.state = None
        self.jpg = {"view": None, "cam": None}
        self.frame = threading.Condition()           # MJPEG writers wait on it: a new frame goes out at once
        self.events, self.procs, self.run_dir, self.ever, self.run_id, self.bumps = [], [], None, False, 0, 0
        self.agent = self.note = ""
        self.testing, self.score = False, [0, 0]          # test tasks running; passed and done
        self.choice = (loaded() or "Q8_0") if is_local() else "openrouter"
        self.lock = threading.Lock()
        self.pub_chat = self.create_publisher(String, "/arena/chat", 10)
        self.pub_action = self.create_publisher(String, "/arena/action", 10)    # a human's answer in a test
        self.pub_ui = self.create_publisher(String, "/arena/ui", 10)
        self.pub_vel = self.create_publisher(Twist, "/cmd_vel", 10)
        self.pub_view = self.create_publisher(String, "/arena/view_cmd", 10)
        self.create_subscription(String, "/arena/info", self.on_info, LATCHED)
        self.create_subscription(String, "/arena/state", self.on_state, 5)
        self.create_subscription(CompressedImage, "/arena/live/view", lambda m: self.on_jpg("view", m), 2)
        self.create_subscription(CompressedImage, "/arena/live/camera", lambda m: self.on_jpg("cam", m), 2)

    def on_jpg(self, key, m):
        with self.frame:
            self.jpg[key] = bytes(m.data)
            self.frame.notify_all()

    def on_info(self, m):
        self.info = json.loads(m.data)

    def on_state(self, m):
        s = json.loads(m.data)
        with self.lock:
            hit = bool(s.get("collided"))
            new_hit = hit and not getattr(self, "_hit", False)              # count each new contact once
            self.bumps += int(new_hit)
            self._hit = hit
            s["bumps"] = self.bumps
            before = (self.state or {}).get("bumped")
            self.state = s
        if s.get("bumped") and not before:    # the bump sensor, for the human: one line per bump
            self.add("fail", "bumped into something" + (f" (from {s['bumped']})" if s.get("bumped") else ""))

    def add(self, kind, text):
        with self.lock:
            self.events.append({"i": len(self.events), "kind": kind, "text": text})

    def clear(self):
        """Stop what runs, here or left from before, and wipe the page."""
        self.stop()
        self.ever, self.testing = True, False
        if os.name == "nt":                          # leftovers of an earlier run would drive the new robot
            for mod in ("arena.agent_node", "arena.sim_node"):
                subprocess.call(["wmic", "process", "where", f"commandline like '%{mod}%'", "call", "terminate"],
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        self.events, self.info, self.state, self.bumps, self.agent = [], None, None, 0, ""
        self.run_id += 1

    def start(self, req):
        self.clear()
        env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
        scene = req.get("scene") or "build/scenes/office"
        sim = [sys.executable, "-m", "arena.sim_node", "--scene", scene]
        if req.get("spawn"):
            sim += ["--spawn", req["spawn"]]
        if req.get("text"):
            sim += ["--task", req["text"]]
        self.procs = [self._spawn(sim, env, "sim")]
        self.add("sys", f"--- started {scene}")
        if req.get("agent"):
            time.sleep(1.5)
            self.set_agent(req["agent"])

    def test(self, req):
        """Run test task number req["task"] (0 = all of them) with tools/validate.py, shown on this page."""
        agent = req.get("agent") if req.get("agent") in agents() else ""     # "": the human does it
        only = int(req.get("task") or 0)
        self.clear()
        self.testing, self.score, self.agent, self.now = True, [0, 0], agent, ""
        env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8", VALIDATE_DOMAIN_ID=os.environ.get("ROS_DOMAIN_ID", "0"))
        who = os.path.splitext(os.path.basename(agent))[0] or "manual"
        cmd = [sys.executable, "tools/validate.py", "--show", "--out", "output/web_" + who]     # not a full score's folder
        cmd += ["--agent", agent] if agent else ["--manual"]
        self.add("sys", f"--- test {only or 'of all tasks'}, agent: {os.path.basename(agent) or 'none (manual control)'}")
        self.procs = [self._spawn(cmd + (["--only", str(only)] if only else []), env, "test")]

    def set_agent(self, agent):
        """Replace the running agent ('' = none); the sim keeps running."""
        if self.testing or not self.running():
            return
        self._kill(self.procs[1:])
        del self.procs[1:]
        self.agent = agent if agent in agents() else ""
        self.pub_ui.publish(String(data=json.dumps({"halt": "quiet"})))   # drop what the old agent was driving
        with self.lock:                       # a switch starts clean: new agent process (empty memory), empty log
            self.events, self.now = [], ""
            self.run_id += 1                  # tells the page to wipe both columns
        if agent in agents():
            env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
            self.procs.append(self._spawn([sys.executable, "-m", "arena.agent_node", agent], env, "agent"))
        self.add("sys", f"--- agent: {os.path.basename(agent) or 'none (manual control)'}")

    def set_model(self, choice):
        """Which model the agents ask. The agent starts again (clean) once the model is ready."""
        if choice not in models() or self.note:      # one loading at a time
            return
        self.choice = choice
        os.environ["LLM"] = "openrouter" if choice == "openrouter" else "local"      # for agents started from now
        if choice == "openrouter" or loaded() == choice:
            return self.set_agent(self.agent)
        self.note = f"loading {choice}, about half a minute..."
        self.set_agent(self.agent)
        threading.Thread(target=self._load, args=(choice,), daemon=True).start()

    def _load(self, choice):
        subprocess.call(["wmic", "process", "where", "name='llama-server.exe' and commandline like '%8090%'",
                         "call", "terminate"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        time.sleep(1)
        small = subprocess.STARTUPINFO(dwFlags=subprocess.STARTF_USESHOWWINDOW, wShowWindow=7)      # minimized
        subprocess.Popen(["cmd", "/c", os.path.join(ROOT, "local_llm.bat"), choice],
                         startupinfo=small, creationflags=subprocess.CREATE_NEW_CONSOLE)
        end = time.time() + 180
        while time.time() < end and not server("/health"):
            time.sleep(1)
        ready = bool(server("/health"))
        self.note = ""
        self.set_agent(self.agent)                  # a clean start: the questions while loading failed
        if not ready:
            self.add("fail", f"the local model {choice} did not start: see its window")

    def _spawn(self, cmd, env, tag):
        p = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                             encoding="utf-8", errors="replace", creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        threading.Thread(target=self._read, args=(p, tag), daemon=True).start()
        return p

    now = ""                         # of the agent's last question to the AI

    def _read(self, p, tag):
        for line in p.stdout:
            line = "".join(c for c in line if c.isprintable()).rstrip()
            if line.startswith("PROMPT "):               # what the agent asks the AI
                _, sensors, now = json.loads(line[7:]).rpartition(chr(10) + "NOW" + chr(10))     # panel on top: the
                if sensors:                              # sensor values only; a question without them (instructions
                    self.now = now.split(chr(10) + "memory")[0]     # only) changes nothing, memory is in the chat
                continue
            if line and not line.endswith(" ready") and not (tag == "agent" and re.fullmatch(r"[\s.#?^\dA-Z@*+-]{12,}", line)):   # agents print ASCII maps for themselves
                line = re.sub(r"^\[(INFO|WARN)\] \[[\d.]+\] \[\w+\]: ", "", line)    # ROS log prefix
                line = re.sub(r"^Arena running, output -> .*", "Arena running", line)
                said = re.match(r"(?:\[robot\] )?(sees|failed|shortened|says|tool):", line)
                kind = {"sees": "saw", "failed": "fail", "shortened": "fail", "tool": "tool"}.get(said[1], "sys") if said else "sys"
                if tag == "test" and line.startswith(("PASS ", "FAIL ")):
                    self.score = [self.score[0] + line.startswith("PASS"), self.score[1] + 1]
                    kind = "saw" if line.startswith("PASS") else "fail"
                self.add(kind, line if tag in ("sim", "test") or said else f"[{tag}] {line}")

    def stop(self):
        self._kill(self.procs)
        if self.procs:
            self.add("sys", "--- stopped")
        self.procs = []

    def _kill(self, procs):
        for p in procs:
            if p.poll() is None:
                subprocess.call(["taskkill", "/PID", str(p.pid), "/T", "/F"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) \
                    if os.name == "nt" else p.kill()

    def running(self):
        return any(p.poll() is None for p in self.procs)


def tasks():
    """The test tasks of tests/tasks.py, for the page's task menu: pick one and the robot starts at its point."""
    spec = importlib.util.spec_from_file_location("arena_tasks", os.path.join(ROOT, "tests", "tasks.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return [{"id": t["id"], "spawn": ",".join(map(str, t["start"])), "msgs": [s["msg"] for s in t["steps"]],
             "rule": module.rules(t)} for t in module.TASKS]


def scenes():
    return sorted(os.path.relpath(os.path.dirname(p), ROOT).replace(os.sep, "/")
                  for p in glob.glob(os.path.join(ROOT, "build", "scenes", "*", "scene.xml")))


def agents():
    return sorted(os.path.relpath(p, ROOT).replace(os.sep, "/") for p in glob.glob(os.path.join(ROOT, "agents", "*.py")))


class Server(ThreadingHTTPServer):
    daemon_threads = True

    def handle_error(self, request, client_address):     # a browser closing a kept-alive connection is normal
        if not isinstance(sys.exc_info()[1], (ConnectionError, OSError)):
            super().handle_error(request, client_address)


def make_handler(node: Web):
    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"                # keep-alive: no new connection per key press or drag

        def log_message(self, *a):
            pass

        def send(self, body, ctype="application/json", code=200):
            if not isinstance(body, bytes):
                body = (json.dumps(body) if not isinstance(body, str) else body).encode()
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def mjpeg(self, key):
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=f")
            self.end_headers()
            last = None
            try:
                while True:
                    with node.frame:                 # wake up the moment a new frame arrives
                        node.frame.wait_for(lambda: node.jpg[key] is not None and node.jpg[key] is not last, timeout=1.0)
                        j = node.jpg[key]
                    if j is not None and j is not last:
                        last = j
                        self.wfile.write(b"--f\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n" % len(j) + j + b"\r\n")
                        self.wfile.flush()
            except (ConnectionError, OSError):
                return

        def do_GET(self):
            p, _, q = self.path.partition("?")
            if p in ("/", "/index.html"):
                return self.send(open(PAGE, "rb").read(), "text/html; charset=utf-8")
            if p == "/api/config":
                return self.send({"scenes": scenes(), "agents": agents(), "models": models(), "tasks": tasks()})
            if p == "/api/state":
                m = re.search(r"since=(\d+)", q)
                since = int(m.group(1)) if m else 0
                with node.lock:
                    return self.send({"running": node.running(), "ever": node.ever, "run": node.run_id, "info": node.info, "state": node.state, "agent": node.agent, "model": node.choice,
                                      "test": f"passed {node.score[0]} of {node.score[1]}" if node.testing else "", "note": node.note, "now": node.now,
                                      "events": node.events[since:], "next": len(node.events)})
            if p == "/stream/view":
                return self.mjpeg("view")
            if p == "/stream/cam":
                return self.mjpeg("cam")
            if p == "/map.png" and node.info:
                f = os.path.join(node.info["map_dir"], "map.png")
                if os.path.isfile(f):
                    return self.send(open(f, "rb").read(), "image/png")
            self.send("not found", "text/plain", 404)

        def do_POST(self):
            try:
                req = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
            except ValueError:
                req = {}
            try:
                if self.path == "/api/start":
                    node.start(req)
                elif self.path == "/api/test":
                    node.test(req)
                elif self.path == "/api/agent":
                    node.set_agent(req.get("agent") or "")
                elif self.path == "/api/model":
                    node.set_model(req.get("model") or "")
                elif self.path == "/api/stop":
                    node.stop()
                elif node.testing and node.agent and self.path in ("/api/chat", "/api/goto", "/api/halt", "/api/drive"):
                    pass                    # an agent is being tested: hands off
                elif node.testing and self.path == "/api/chat":      # your answer: it ends this message of the task
                    node.pub_action.publish(String(data=json.dumps({"finish": (req.get("text") or "").strip()[:1000] or "done"})))
                elif node.agent and self.path in ("/api/goto", "/api/halt", "/api/drive"):
                    pass                    # with an agent the human only talks
                elif self.path == "/api/chat" and (req.get("text") or "").strip():   # the sim logs it as 'human:'
                    node.pub_chat.publish(String(data=req["text"].strip()[:1000]))
                elif self.path == "/api/goto":
                    node.pub_ui.publish(String(data=json.dumps({"goto": [float(req["x"]), float(req["y"])], "add": bool(req.get("add"))})))
                elif self.path == "/api/halt":
                    node.pub_ui.publish(String(data=json.dumps({"halt": 1})))
                elif self.path == "/api/drive":
                    t = Twist()
                    t.linear.x, t.angular.z = float(req.get("lin", 0)), float(req.get("ang", 0))
                    node.pub_vel.publish(t)
                elif self.path == "/api/view":
                    node.pub_view.publish(String(data=json.dumps(req)))
                else:
                    return self.send({"error": "unknown"}, code=404)
            except (KeyError, TypeError, ValueError):
                return self.send({"error": "bad request"}, code=400)
            self.send({"ok": True})
    return H


def main():
    rclpy.init()
    node = Web()
    threading.Thread(target=rclpy.spin, args=(node,), daemon=True).start()
    port = int(os.environ.get("ARENA_UI_PORT", "8080"))
    srv = Server(("127.0.0.1", port), make_handler(node))
    # the two endless MJPEG streams get their own port: a browser allows only 6 connections per host:port, and
    # streams sharing the API port made every drag, zoom and key press wait in a queue
    streams = Server(("127.0.0.1", port + 1), make_handler(node))
    threading.Thread(target=streams.serve_forever, daemon=True).start()
    url = f"http://localhost:{port}"
    print(f"RoverArena UI: {url}  (close this window to stop)", flush=True)
    if "--no-browser" not in sys.argv:
        threading.Timer(0.5, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        node.stop()


if __name__ == "__main__":
    main()
