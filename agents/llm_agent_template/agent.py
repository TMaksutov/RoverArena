"""
Template for an LLM / VLM brain that talks to a model over an OpenAI-compatible API
(OpenRouter, a proxy, llama.cpp server, ollama, vLLM ...). Copy this folder and change
`build_prompt()` / `parse_intent()`.

Config (agent_config in the arena JSON, or --config for the remote client):
    {"base_url": "https://openrouter.ai/api/v1",
     "api_key_env": "OPENROUTER_API_KEY",     # name of the env var holding YOUR key
     "api_key": null,                         # or the key itself (don't commit it)
     "model": "qwen/qwen2.5-vl-7b-instruct",  # must be on the competition whitelist
     "think_every_s": 2.0, "timeout_s": 20, "max_tokens": 200, "temperature": 0.2}

Without a key the agent runs in "stub" mode (slow wander), so the arena still works.

Loop design: the model is much slower than the 10 Hz control rate, so the request runs
in a background thread. At reset the robot gets the map of the room
(info["map_dir"], ROS occupancy grid) and every tick its pose (obs.pose = x, y, yaw).
The prompt shows the map as a spreadsheet-style ASCII grid (arena.mapdata.to_ascii) and
the model answers with a target cell; the built-in planner drives there (Action.go_to)
and reports progress in obs.nav. The camera works on request: before each model call we
send Action(look=True) (if the 5 s cooldown has passed) and think with the photo that comes
back; otherwise we reuse the last one. The map marks where we drove (o), what photos have
shown (,) and the current camera view (*); obs.front_m is the free distance ahead.
"""
import base64
import io
import json
import math
import os
import re
import threading
import time
import urllib.request

from PIL import Image

from arena.agent_api import Action, BaseAgent, Observation
from arena.mapdata import load_map, to_ascii

CELL_M = 0.5   # ASCII grid cell size in metres

SYSTEM = (
    "You control a small wheeled robot indoors. You see its front camera and a top-down map "
    "of the room as a grid: columns are letters (west to east), rows are numbers (north at the top), "
    "'#' = wall or furniture, '.' = free floor, '?' = unknown, 'o' = you already drove here, "
    "',' = a photo already showed it, '*' = what your camera sees now, > ^ < v = you and your heading. "
    "Reply ONLY with a JSON object: "
    '{"go_to": "C7" (a free cell to drive to) or null, "turn": null or degrees to turn in place '
    '(+ = left), "move": null or metres to drive straight (- = back), '
    '"report": null or {"cell":"C7"}, "finish": true when the task is complete}. '
    'Use only one of go_to / turn / move. '
    "A planner drives to the cell for you and avoids walls."
)


def cell_name(col: int, row: int) -> str:
    s, i = "", col + 1
    while i:
        i, r = divmod(i - 1, 26)
        s = chr(65 + r) + s
    return f"{s}{row + 1}"


def parse_cell(name: str):
    """'C7' -> (col 2, row 6), None if it does not look like a cell."""
    m = re.fullmatch(r"\s*([A-Za-z]+)\s*(\d+)\s*", str(name or ""))
    if not m:
        return None
    col = 0
    for ch in m.group(1).upper():
        col = col * 26 + (ord(ch) - 64)
    return col - 1, int(m.group(2)) - 1


class LLMAgent(BaseAgent):
    def reset(self, info):
        c = self.config
        self.name = info["robot_name"]
        self.base_url = c.get("base_url", "https://openrouter.ai/api/v1").rstrip("/")
        self.api_key = c.get("api_key") or os.environ.get(c.get("api_key_env", "OPENROUTER_API_KEY"), "")
        self.model = c.get("model", "qwen/qwen2.5-vl-7b-instruct")
        self.think_every_s = float(c.get("think_every_s", 2.0))
        self.timeout_s = float(c.get("timeout_s", 20))
        self.max_tokens = int(c.get("max_tokens", 200))
        self.temperature = float(c.get("temperature", 0.2))
        self.intent = {}
        self.goal_xy = None        # current go_to target in metres
        self.map_img, self.map_meta, _ = load_map(info["map_dir"])
        self.k = max(1, int(round(CELL_M / self.map_meta["resolution"])))
        self.last_rgb = None
        self.hfov = float(info.get("camera", {}).get("hfov_deg", 90.0))
        self.want_think = False    # asked for a photo, call the model when it arrives
        self._thread = None
        self._result = None
        self._last_think = -1e9
        self.log_path = os.path.join(info.get("agent_dir", "."), "llm_log.jsonl")
        if not self.api_key:
            print(f"[{self.name}] no API key -> stub mode (set {c.get('api_key_env', 'OPENROUTER_API_KEY')})")

    # ------------------------------------------------------------ model I/O
    # map cell <-> metres (same cells as to_ascii)
    def cell_of(self, x: float, y: float):
        res, (ox, oy) = self.map_meta["resolution"], self.map_meta["origin"][:2]
        h = self.map_img.shape[0]
        return int((x - ox) / res) // self.k, (h - 1 - int((y - oy) / res)) // self.k

    def xy_of(self, col: int, row: int):
        res, (ox, oy) = self.map_meta["resolution"], self.map_meta["origin"][:2]
        h = self.map_img.shape[0]
        return (round(ox + (col + 0.5) * self.k * res, 2), round(oy + h * res - (row + 0.5) * self.k * res, 2))

    def build_prompt(self, obs: Observation) -> list:
        x, y, yaw = obs.pose
        heading = ["east", "north-east", "north", "north-west", "west", "south-west", "south", "south-east"][
            int(round(math.degrees(yaw) / 45.0)) % 8]
        grid = to_ascii(self.map_img, self.map_meta, CELL_M, obs.pose, visited=obs.visited,
                        seen=obs.seen, fov_deg=self.hfov)
        text = (f"Task: {obs.task or 'explore'}\nTime: {obs.time:.1f}s\n"
                f"Map ({CELL_M} m cells):\n{grid}\n"
                f"You are at cell {cell_name(*self.cell_of(x, y))}, facing {heading}.\n"
                f"Motion: {obs.motion}\n"
                f"Free distance straight ahead: {obs.front_m} m\n"
                f"Bumping: {obs.collided}")
        content = [{"type": "text", "text": text}]
        if self.last_rgb is not None:
            buf = io.BytesIO()
            Image.fromarray(self.last_rgb).save(buf, format="JPEG", quality=70)
            url = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()
            content.append({"type": "image_url", "image_url": {"url": url}})
        return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": content}]

    def call_model(self, messages: list):
        """-> (reply text, usage dict from the API or {})."""
        body = json.dumps({"model": self.model, "messages": messages, "max_tokens": self.max_tokens,
                           "temperature": self.temperature}).encode()
        req = urllib.request.Request(self.base_url + "/chat/completions", data=body, headers={
            "Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"})
        with urllib.request.urlopen(req, timeout=self.timeout_s) as r:
            d = json.loads(r.read())
        return d["choices"][0]["message"]["content"], d.get("usage") or {}

    def parse_intent(self, text: str) -> dict:
        m = re.search(r"\{.*\}", text, re.S)
        d = json.loads(m.group(0)) if m else {}
        cell = parse_cell(d.get("go_to"))
        report = d.get("report")
        if isinstance(report, dict) and parse_cell(report.get("cell")):
            report = {"xy": list(self.xy_of(*parse_cell(report["cell"])))}
        turn, move = d.get("turn"), d.get("move")
        return {"go_to": list(self.xy_of(*cell)) if cell else None,
                "turn": float(turn) if isinstance(turn, (int, float)) else None,
                "move": float(move) if isinstance(move, (int, float)) else None,
                "report": report, "finish": bool(d.get("finish"))}

    def stub_intent(self, obs: Observation) -> dict:
        """No API key: drive to a random nearby point so the arena still shows something."""
        import random
        x, y, _ = obs.pose
        return {"go_to": [round(x + random.uniform(-3, 3), 2), round(y + random.uniform(-3, 3), 2)],
                "turn": None}

    def _think(self, messages: list, obs: Observation) -> None:
        t0 = time.time()
        usage = None
        try:
            if self.api_key:
                raw, u = self.call_model(messages)
                usage = {"model": self.model, "prompt_tokens": u.get("prompt_tokens"),
                         "completion_tokens": u.get("completion_tokens"),
                         "latency_s": round(time.time() - t0, 3)}
                intent = self.parse_intent(raw)
            else:
                raw, intent = "", self.stub_intent(obs)
        except Exception as e:                  # network / parse error: keep the old goal, retry next time
            raw, intent = repr(e), {"go_to": None, "turn": None}
        intent["usage"] = usage                  # the arena logs tokens and latency per call
        try:
            with open(self.log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"latency_s": round(time.time() - t0, 2), "raw": raw[:1000],
                                    "intent": intent}) + "\n")
        except OSError:
            pass
        self._result = intent

    # ------------------------------------------------------------ control
    def _start_think(self, obs: Observation) -> None:
        self._thread = threading.Thread(target=self._think, args=(self.build_prompt(obs), obs), daemon=True)
        self._thread.start()

    def act(self, obs: Observation) -> Action:
        if obs.rgb is not None:
            self.last_rgb = obs.rgb
        out = Action()
        if self._result is not None:            # new intent arrived from the model
            self.intent, self._result = self._result, None
            out.usage = self.intent.get("usage")
            if self.intent.get("turn"):
                out.turn = self.intent["turn"]   # the arena turns in place (send once; cancels go_to)
                self.goal_xy = None
            elif self.intent.get("move"):
                out.move = self.intent["move"]   # drive straight and stop (send once)
                self.goal_xy = None
            elif self.intent.get("go_to"):
                self.goal_xy = self.intent["go_to"]
            out.report = self.intent.get("report")
            if self.intent.get("finish"):        # the model thinks the task is done: end the run
                out.finish = out.report or True
                out.report = None
        idle = self._thread is None or not self._thread.is_alive()
        if idle and not self.want_think and obs.time - self._last_think >= self.think_every_s:
            self._last_think = obs.time
            if obs.look.get("ready_in_s", 0) <= 0:
                out.look = True                  # photo first; the model is called when it arrives
                self.want_think = True
            else:
                self._start_think(obs)           # camera on cooldown: think with the last photo
        elif self.want_think and (obs.rgb is not None or obs.look.get("error")):
            self.want_think = False
            self._start_think(obs)
        if out.turn is None and out.move is None and self.goal_xy is not None and obs.nav.get("state") not in ("blocked", "turning"):
            out.go_to = self.goal_xy             # repeating the same target is fine
        return out


def create_agent(config):
    return LLMAgent(config)
