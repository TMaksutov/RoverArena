"""
One web page for everything (start.bat): http://localhost:8080

  * Sandbox (the only mode): pick a map and an agent, chat with it, click the map to send the robot.
  * Live, all on one screen: 3D view of the robot and its camera (drawn by three.js in the page), top-down map with the robot, its trail, go_to target, rooms and objects,
    log of the agent's notes, its tool calls (look, go_to, pixel_to_map, ...) and the arena's messages.

The page talks to this small server (standard library only); the server starts run_arena.py as before
and reads its console output and run folder.
"""
from __future__ import annotations

import glob
import json
import re
import mimetypes
mimetypes.add_type("text/javascript", ".js")   # Windows can map .js to text/plain: modules would not load
import os
import subprocess
import sys
import threading
import time
import urllib.parse
import urllib.request
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "output")
CHAT = os.path.join(OUT, "live_chat.jsonl")
PAGE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "webui.html")


def list_maps():
    """Maps for the sandbox: maps/*.json (public ones) and the scanned homes in assets/scans/*/map.json."""
    out = []
    files = sorted(glob.glob(os.path.join(ROOT, "maps", "*.json"))) + \
        sorted(glob.glob(os.path.join(ROOT, "assets", "scans", "*", "map.json")))
    for path in files:
        try:
            with open(path, encoding="utf-8") as f:
                m = json.load(f)
        except (OSError, ValueError):
            continue
        if m.get("public") is False:
            continue
        out.append({"path": os.path.relpath(path, ROOT), "name": m.get("name") or os.path.basename(path)})
    return out


def list_agents():
    return sorted(os.path.relpath(p, ROOT) for p in glob.glob(os.path.join(ROOT, "agents", "*", "agent.py")))


def intent(j):
    """What the rover means to do next, from its reply: shown as its thought bubble."""
    if not isinstance(j, dict):
        return "Hmm, let me look again..."
    if j.get("answer"):
        return f"I think: {j['answer']}"
    if j.get("done"):
        return "Done! Task complete."
    if j.get("stop"):
        return "Stopping here."
    if j.get("explore"):
        return "Nothing useful here, exploring..."
    if j.get("target"):
        return "I see something, heading there."
    mv = j.get("move")
    if isinstance(mv, list) and len(mv) == 2:
        f, t = mv
        if t and not f:
            return "Turning to look around."
        return "Moving forward." if (f or 0) > 0 else "Backing up."
    return "Thinking..."


NOTE_RE = re.compile(r'"note"\s*:\s*"((?:[^"\\]|\\.)*)"')   # the note of a reply whose JSON is broken


class Run:
    """The run_arena.py process and everything read from it."""

    def __init__(self):
        self.lock = threading.RLock()
        self.proc = None
        self.events = []            # {"i", "kind": sys|tool|robot|human|you|result, "text"}
        self.label, self.mode = "", ""
        self.run_dir = None         # folder of the current run
        self.llm_pos = self.log_pos = 0
        self.trail, self.pose, self.nav, self.t, self.bumps = [], None, None, 0.0, 0
        self.thought, self.photo, self.task = None, None, None
        self.target = self.path = None
        self.gt = None

    # ------------------------------------------------------------------ events
    def add(self, kind, text):
        with self.lock:
            self.events.append({"i": len(self.events), "kind": kind, "text": text})

    def running(self):
        return self.proc is not None and self.proc.poll() is None

    # ------------------------------------------------------------------ control
    def start(self, req):
        self.stop()
        agent = req.get("agent") or os.path.join("agents", "simple_vlm", "agent.py")
        args = ["--agent", agent, "--chat-file", CHAT, "--live"]
        text = (req.get("text") or "").strip()
        if text:
            args += ["--text", text]
        if req.get("map"):
            args += ["--map", req["map"]]
        if req.get("spawn"):
            args += ["--spawn", req["spawn"]]
        where = os.path.basename(os.path.dirname(req["map"])) if req.get("map", "").endswith("map.json")             else os.path.splitext(os.path.basename(req.get("map") or "office"))[0]
        label = f"Sandbox ({where})" + (f": {text}" if text else "")
        mode = "sandbox"
        self.map_path, self.agent = req.get("map") or "", agent
        os.makedirs(OUT, exist_ok=True)
        open(CHAT, "w").close()
        env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1",
                   PATH=os.path.join(ROOT, ".venv", "Library", "bin") + os.pathsep + os.environ.get("PATH", ""))
        py = sys.executable.replace("pythonw.exe", "python.exe")
        with self.lock:
            self.events, self.label, self.mode = [], label, mode
            self._new_run(None)
        self.proc = subprocess.Popen([py, "-u", os.path.join(ROOT, "run_arena.py")] + args, cwd=ROOT, env=env,
                                     stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                     encoding="utf-8", errors="replace",
                                     creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        threading.Thread(target=self._read, args=(self.proc,), daemon=True).start()
        self.add("sys", f"--- {label}")
        self.add("sys", "Write to the robot below or click the map: it does what you say.")

    def stop(self):
        if self.running():
            if os.name == "nt":                       # also the brain subprocesses
                subprocess.call(["taskkill", "/PID", str(self.proc.pid), "/T", "/F"],
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            else:
                self.proc.kill()
            self.add("sys", "--- stopped")
        self.proc = None

    def chat(self, text):
        if not self.running():
            self.add("sys", "(nothing is running: press Start first)")
            return
        with open(CHAT, "a", encoding="utf-8") as f:
            f.write(json.dumps({"to": "*", "text": text}) + "\n")
        self.add("you", text)
        self._set_task(text)

    def drive(self, lin, ang):
        """Sandbox arrow keys: one [linear, angular] command for the robot, through the chat file."""
        if not self.running() or self.mode != "sandbox":
            return
        with open(CHAT, "a", encoding="utf-8") as f:
            f.write(json.dumps({"to": "*", "drive": [lin, ang]}) + "\n")

    def halt(self):
        """Sandbox map right click: stop the robot and cancel its path."""
        if not self.running() or self.mode != "sandbox":
            return
        with open(CHAT, "a", encoding="utf-8") as f:
            f.write(json.dumps({"to": "*", "halt": True}) + "\n")
        self._set_task(None)

    def goto(self, x, y):
        """Sandbox map click: send the robot to (x, y) with its path planner, through the chat file."""
        if not self.running() or self.mode != "sandbox":
            return
        with open(CHAT, "a", encoding="utf-8") as f:
            f.write(json.dumps({"to": "*", "goto": [x, y]}) + "\n")
        self._set_task(f"Drive to the point [{x:.1f}, {y:.1f}]", click=True)

    def _set_task(self, text, click=False):
        """The human's latest command, shown in the 3D view until the agent finishes it (or a stop)."""
        with self.lock:
            self.task = {"text": text, "t": self.t, "click": click} if text else None

    def _frame_at(self, t):
        """The saved camera frame closest before sim time t (frames: every 5th control step at 10 Hz)."""
        fd = os.path.join(self.run_dir, "participant", "frames")
        k = int(t * 10) // 5 * 5
        for i in range(k, max(-1, k - 50), -5):
            f = os.path.join(fd, f"frame_{i:05d}.png")
            if os.path.isfile(f):
                return "/out/" + os.path.relpath(f, OUT).replace(os.sep, "/")
        return None

    # ------------------------------------------------------------------ reading
    def _new_run(self, run_dir):
        self.run_dir, self.llm_pos, self.log_pos = run_dir, 0, 0
        self.trail, self.pose, self.nav, self.t, self.bumps, self.target, self.gt = [], None, None, 0.0, 0, None, None
        self.path = None
        self.thought, self.photo, self.task = None, None, None   # latest agent note, the photo it was given, the human's open command

    def _read(self, proc):
        for line in proc.stdout:
            line = line.rstrip()
            if not line:
                continue
            if "output -> " in line:
                with self.lock:
                    self._new_run(line.split("output -> ", 1)[1].strip())
                continue
            if " tool @ " in line:
                text = line.split("] ", 1)[-1].replace("tool @ ", "")
                if ": go_to(" in text:
                    try:
                        self.target = json.loads(text.split("go_to(", 1)[1].split(") ->", 1)[0])
                    except ValueError:
                        pass
                self.add("tool", text)
            elif " human @ " in line:
                continue                               # the page already shows what you typed
            else:
                self.add("sys", line)
        self.add("sys", "--- run ended")

    def _poll_files(self):
        """Agent notes (llm_log.jsonl) and robot pose (log.jsonl) of the current run."""
        rd = self.run_dir
        if not rd or not os.path.isdir(rd):
            return
        if self.gt is None:
            try:
                with open(os.path.join(rd, "scene_ground_truth.json"), encoding="utf-8") as f:
                    g = json.load(f)
                self.gt = {"rooms": g.get("rooms", {}), "overview_camera": g.get("overview_camera"),
                           "objects": [{k: o.get(k) for k in ("name", "kind", "x", "y")} for o in g.get("objects", [])]}
            except (OSError, ValueError):
                pass
        for path, attr in ((os.path.join(rd, "participant", "agent", "llm_log.jsonl"), "llm_pos"),
                           (os.path.join(rd, "participant", "log.jsonl"), "log_pos")):
            if not os.path.isfile(path):
                continue
            with open(path, encoding="utf-8") as f:
                f.seek(getattr(self, attr))
                data = f.read()
            end = data.rfind("\n") + 1
            setattr(self, attr, getattr(self, attr) + len(data[:end].encode("utf-8")))
            for line in data[:end].splitlines():
                try:
                    d = json.loads(line)
                except ValueError:
                    continue
                if attr == "llm_pos":
                    reply = d.get("reply") or ""
                    note, j = reply, None
                    try:
                        j = json.loads(reply[reply.index("{"):reply.rindex("}") + 1])
                        note = j.get("note") or reply
                        if j.get("answer"):
                            note += f'  [answer: {j["answer"]}]'
                    except ValueError:                  # broken JSON from a small model: still pull out the note
                        m = NOTE_RE.search(reply)
                        if m:
                            note = m.group(1)
                    tt = d.get("t", 0)
                    self.thought = {"text": intent(j), "t": tt}
                    self.photo = {"url": self._frame_at(tt), "note": note, "t": tt}
                    try:
                        j = json.loads(reply[reply.index("{"):reply.rindex("}") + 1])
                    except ValueError:
                        j = {}
                    if self.task and not self.task["click"] and tt > self.task["t"] + 1 and (j.get("done") or j.get("stop")):
                        self.task = None                   # the agent says it is finished (or stops for it)
                    lat = (d.get("usage") or {}).get("latency_s")
                    self.add("robot", f"{d.get('t', 0):.0f}s: {note}" + (f"  ({lat:.1f} s)" if lat else ""))
                else:
                    p = d.get("gt_pose")
                    if p:
                        self.pose, self.t, self.nav = p, d.get("t", 0), d.get("nav")
                        self.path = d.get("nav_path")
                        if d.get("nav_target"):
                            self.target = d["nav_target"]
                        elif d.get("nav") in ("idle", "reached", "blocked"):
                            self.target = None
                        self.bumps += int(bool(d.get("collided")))
                        if self.task and self.task["click"] and self.t > self.task["t"] + 1 and d.get("nav") in ("reached", "idle", "blocked"):
                            self.task = None
                        if not self.trail or abs(self.trail[-1][0] - p[0]) + abs(self.trail[-1][1] - p[1]) > 0.1:
                            self.trail.append([round(p[0], 2), round(p[1], 2)])

    def _run_files(self, rd):
        """The run's map (map.png + map.yaml) and 3D scene: read once per run, once they exist."""
        c = getattr(self, "_files_cache", None)
        if c and c[0] == rd and c[1] is not None and c[2] is not None:
            return c[1], c[2]
        map_info = scene3d = None
        if rd:
            mp = os.path.join(rd, "map")
            if os.path.isfile(os.path.join(mp, "map.png")):
                meta = {}
                try:
                    for ln in open(os.path.join(mp, "map.yaml"), encoding="utf-8"):
                        k, _, v = ln.partition(":")
                        meta[k.strip()] = v.strip()
                    map_info = {"url": os.path.relpath(os.path.join(mp, "map.png"), OUT).replace(os.sep, "/"),
                                "res": float(meta["resolution"]),
                                "origin": json.loads(meta["origin"])[:2],
                                "w": int(meta["width"]), "h": int(meta["height"])}
                except (OSError, KeyError, ValueError):
                    map_info = None
            if os.path.isfile(os.path.join(rd, "scene3d.json")):
                scene3d = "/out/" + os.path.relpath(os.path.join(rd, "scene3d.json"), OUT).replace(os.sep, "/")
        self._files_cache = (rd, map_info, scene3d)
        return map_info, scene3d

    def state(self, since, tsince=0):
        with self.lock:
            self._poll_files()
            rd = self.run_dir
            map_info, scene3d = self._run_files(rd)
            return {"running": self.running(), "label": self.label, "mode": self.mode, "scene3d": scene3d,
                    "events": self.events[since:], "next": len(self.events),
                    "pose": self.pose, "t": self.t, "nav": self.nav, "bumps": self.bumps,
                    "trail": self.trail[max(tsince, len(self.trail) - 1500):], "trail_next": len(self.trail),
                    "trail_id": id(self.trail), "target": self.target, "path": self.path, "gt": self.gt,
                    "map": map_info, "thought": self.thought, "photo": self.photo, "task": self.task, "map_path": getattr(self, "map_path", ""), "agent": getattr(self, "agent", "")}


RUN = Run()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, body, ctype="application/json"):
        if isinstance(body, (dict, list)):
            body = json.dumps(body).encode("utf-8")
        elif isinstance(body, str):
            body = body.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _file(self, path):
        size = os.path.getsize(path)
        self.send_response(200)
        self.send_header("Content-Type", mimetypes.guess_type(path)[0] or "application/octet-stream")
        # the project's own JS changes while the server runs: revalidate it; three.js and scans keep a cache
        self.send_header("Cache-Control", "no-cache" if os.sep + "web" + os.sep in path else "max-age=600")
        self.send_header("Content-Length", str(size))
        self.end_headers()
        try:
            with open(path, "rb") as f:
                while True:
                    chunk = f.read(1 << 20)
                    if not chunk:
                        break
                    self.wfile.write(chunk)
        except (ConnectionError, OSError):
            pass

    def _poses(self):
        """Server-sent events: <run>/live_poses.json each time the arena rewrites it (~30 per second)."""
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        last = None
        try:
            while True:
                rd = RUN.run_dir
                path = os.path.join(rd, "live_poses.json") if rd else None
                try:
                    m = os.path.getmtime(path) if path else None
                except OSError:
                    m = None
                if m is not None and (path, m) != last:
                    try:
                        with open(path, "rb") as f:
                            data = f.read().strip()
                    except OSError:
                        data = b""
                    if data:
                        last = (path, m)
                        self.wfile.write(b"data: " + data + b"\n\n")
                        self.wfile.flush()
                time.sleep(0.01)
        except (ConnectionError, OSError):
            return

    def do_GET(self):
        u = urllib.parse.urlparse(self.path)
        q = urllib.parse.parse_qs(u.query)
        if u.path in ("/", "/index.html"):
            with open(PAGE, "rb") as f:
                return self._send(200, f.read(), "text/html; charset=utf-8")
        if u.path == "/api/config":
            return self._send(200, {"agents": list_agents(), "maps": list_maps()})
        if u.path == "/live/poses":
            return self._poses()
        for pre, sub in (("/vendor/three/", ("vendor", "three")), ("/web/", ("web",))):
            if u.path.startswith(pre):   # three.js r170 (MIT, kept in the project: works offline), shared JS
                base = os.path.realpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), *sub))
                path = os.path.realpath(os.path.join(base, urllib.parse.unquote(u.path[len(pre):])))
                if not path.startswith(base + os.sep) or not os.path.isfile(path):
                    return self._send(404, "not found", "text/plain")
                return self._file(path)
        if u.path.startswith("/files/assets/"):     # meshes and textures for the browser's 3D view
            rel = urllib.parse.unquote(u.path[7:])
            base = os.path.realpath(os.path.join(ROOT, "assets"))
            path = os.path.realpath(os.path.join(ROOT, rel))
            if not path.startswith(base + os.sep) or not os.path.isfile(path):
                return self._send(404, "not found", "text/plain")
            return self._file(path)
        if u.path == "/api/state":
            return self._send(200, RUN.state(int(q.get("since", ["0"])[0]), int(q.get("tsince", ["0"])[0])))
        if u.path.startswith("/out/"):               # files of output/ only
            rel = urllib.parse.unquote(u.path[5:])
            path = os.path.realpath(os.path.join(OUT, rel))
            if not path.startswith(os.path.realpath(OUT) + os.sep) or not os.path.isfile(path):
                return self._send(404, "not found", "text/plain")
            with open(path, "rb") as f:
                return self._send(200, f.read(), mimetypes.guess_type(path)[0] or "application/octet-stream")
        self._send(404, "not found", "text/plain")

    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0)
        try:
            req = json.loads(self.rfile.read(n) or b"{}")
        except ValueError:
            req = {}
        if self.path == "/api/start":
            RUN.start(req)
        elif self.path == "/api/stop":
            RUN.stop()
        elif self.path == "/api/chat":
            if (req.get("text") or "").strip():
                RUN.chat(req["text"].strip()[:1000])
        elif self.path == "/api/drive":
            try:
                RUN.drive(max(-1.0, min(1.0, float(req.get("lin", 0)))), max(-3.0, min(3.0, float(req.get("ang", 0)))))
            except (TypeError, ValueError):
                pass
        elif self.path == "/api/goto":
            try:
                RUN.goto(float(req["x"]), float(req["y"]))
            except (KeyError, TypeError, ValueError):
                pass
        elif self.path == "/api/halt":
            RUN.halt()
        elif self.path == "/api/shutdown":           # a newer start.bat replaces this server
            RUN.stop()
            self._send(200, {"ok": True})
            threading.Thread(target=self.server.shutdown, daemon=True).start()
            return
        else:
            return self._send(404, {"error": "unknown"})
        self._send(200, {"ok": True})


def main():
    port = int(os.environ.get("ARENA_UI_PORT", "8080"))
    ThreadingHTTPServer.allow_reuse_address = False   # Windows would let two servers share the port
    ThreadingHTTPServer.daemon_threads = True          # open video streams must not keep us alive
    try:
        srv = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    except OSError:                                    # an older UI is still running: ask it to quit
        try:
            urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{port}/api/shutdown", data=b"{}"),
                                   timeout=3).read()
        except Exception:
            pass
        time.sleep(1.5)
        try:
            srv = ThreadingHTTPServer(("127.0.0.1", port), Handler)
        except OSError:
            print(f"Port {port} is busy (another program or an old arena window). Close it and run start.bat again.")
            input("Press Enter to exit")
            return
    url = f"http://localhost:{port}"
    print(f"RoverArena UI: {url}  (close this window to stop)")
    if "--no-browser" not in sys.argv:
        threading.Timer(0.5, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        RUN.stop()


if __name__ == "__main__":
    main()
