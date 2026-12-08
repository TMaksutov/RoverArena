"""
The simplest LLM agent that works: the robot drives itself, the model is its eyes.

  * Driving: waypoints every 1.5 m on the free part of the map; the robot goes (Action go_to, the arena's A*)
    to the nearest unexplored one (big unexplored areas first). No blind turns, no driving into walls.
  * Eyes: a photo whenever the camera is ready. One small vision model (OpenRouter, key in .env) answers in
    JSON: what it sees, where in the photo the thing it needs is (then pixel_to_map -> go_to there),
    and whether the task is done. A target is approached to ~0.3-0.6 m, not driven into.
  * Against hallucinations: "done" counts only on a photo taken after the robot reached the point the model
    showed (or right after the human spoke). A point that turned out wrong is not visited again.
  * Memory = the model's last notes; log = agent/llm_log.jsonl (prompt, reply, tokens, latency).

Config (agent_config): {"model": "mistralai/ministral-3b-2512", "memory": 4, "max_tokens": 200}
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

import numpy as np
from PIL import Image

from arena.agent_api import Action, BaseAgent
from arena.mapdata import load_map

SYSTEM = """You are the eyes of a small indoor robot. It drives itself; you look at the photo from its front camera and decide.
Reply with ONE JSON object and nothing else:
{"note": "what you see, one short sentence",
 "target": [x, y] or null,
 "move": [forward_m, left_m] or null,
 "explore": true or false,
 "stop": true or false,
 "done": true or false,
 "answer": null}
target: where in the photo the thing you need is: the object itself, or the doorway or floor of the room you must reach.
  x, y from 0 to 1000 (0,0 = top left corner, 1000,1000 = bottom right). null if you do not clearly see it.
done: true only if the task is complete right now (you are next to the object or inside the room). Never on the first look
  at a new request: give a target or move first. If the human tells you to stop, use stop, not done.
move: a plain motion the human asked for, in metres from the robot now: "go 2 m ahead" = [2, 0], "1 m back" = [-1, 0],
  "a bit left" = [0.5, 0.5]. Use it instead of target when the human gives a direction or distance, not an object.
explore: true only if the thing you need is not in the photo and the robot should search for it on its own.
stop: true when everything the human asked is done and there is nothing more to do: the robot then stands still
  and waits for the human's next message. Also true if the human tells you to stop or wait.
answer: what the task asks you to say, if anything.
A question from the human ("what do you see?") is answered in note and answer with stop true: do not drive for it.
Be strict: posters, flags and signs on walls are not objects. If unsure, target null and let the robot explore."""

STEP = 1.5          # waypoint grid, m
CLEAR = 0.4         # waypoint distance from walls and furniture, m
NEAR = 0.7          # stop this close to a target point, m
FAR = 5.0           # a target farther than this in the photo is not trusted (small model, small photo)


def free_waypoints(img, meta):
    """Points on a STEP grid with at least CLEAR metres of free space around them."""
    res, (ox, oy) = meta["resolution"], meta["origin"][:2]
    h, w = img.shape
    occ = np.pad((img != 254).astype(np.int32), 1)
    s = occ.cumsum(0).cumsum(1)
    r = int(CLEAR / res)
    pts = []
    for row in range(r, h - r, int(STEP / res)):
        for col in range(r, w - r, int(STEP / res)):
            a, b, c, d = row - r, row + r + 1, col - r, col + r + 1
            if s[b, d] - s[a, d] - s[b, c] + s[a, c] == 0:
                pts.append((ox + (col + 0.5) * res, oy + (h - 1 - row + 0.5) * res))
    return pts


class SimpleVLM(BaseAgent):
    def reset(self, info):
        c = self.config
        self.model = c.get("model", "mistralai/ministral-3b-2512")
        self.max_tokens = int(c.get("max_tokens", 200))
        self.memory, self.memory_len = [], int(c.get("memory", 4))
        self.key = os.environ.get("OPENROUTER_API_KEY", "")
        self.log_path = os.path.join(info.get("agent_dir", "."), "llm_log.jsonl")
        img, meta, _ = load_map(info["map_dir"])
        self.waypoints = free_waypoints(img, meta)
        self.dead = set()            # waypoints the planner could not reach
        self.goal = None             # ("wp", index) or ("target", (x, y))
        self.checked = []            # target points that turned out wrong
        self.arrived_at = None       # time we reached a target point (waiting for a confirming photo)
        self.thinking, self.reply, self.photo_t, self.pending_px = False, None, None, None
        self.start, self.human, self.human_t = None, [], -1e9
        self.heard, self.asked_n, self.explore, self.handled_n = False, 0, False, 0
        self.stopped = False             # the human stopped the robot: no driving until they say something new
        self.goal_was, self.goal_t = None, -1e9          # when the current goal was set (stale motion states)

    # ---------------------------------------------------------------- map
    def unexplored(self, obs):
        if not self.waypoints:
            return []
        vis = np.array(obs.visited or [obs.pose[:2]])
        seen = {(math.floor(x / 0.25), math.floor(y / 0.25)) for x, y in (obs.seen or [])}
        out = []
        for i, (x, y) in enumerate(self.waypoints):
            if i in self.dead or (math.floor(x / 0.25), math.floor(y / 0.25)) in seen:
                continue
            if np.min(np.hypot(vis[:, 0] - x, vis[:, 1] - y)) > STEP:
                out.append(i)
        if not out:                  # everything explored: start over (things may be missed)
            self.dead.clear()
            return [i for i in range(len(self.waypoints))]
        return out

    def where(self, obs, x, y):
        dx, dy = x - obs.pose[0], y - obs.pose[1]
        a = math.degrees(math.atan2(dy, dx) - obs.pose[2])
        a = (a + 180) % 360 - 180
        side = "ahead" if abs(a) < 30 else ("behind" if abs(a) > 120 else ("left" if a > 0 else "right"))
        return math.hypot(dx, dy), side

    def next_waypoint(self, obs):
        """Nearest unexplored waypoint, preferring big unexplored areas (new rooms) and what is ahead."""
        cand = self.unexplored(obs)
        pts = np.array([self.waypoints[i] for i in cand])

        def cost(k):
            d, side = self.where(obs, *pts[k])
            crowd = int((np.hypot(*(pts - pts[k]).T) < 2.5 * STEP).sum())
            return d - 0.7 * crowd + {"ahead": 0, "left": 1, "right": 1, "behind": 2.5}[side]
        return cand[min(range(len(cand)), key=cost)] if cand else None

    # ---------------------------------------------------------------- model
    def ask(self, obs, status):
        text = (f"Task: {obs.task}\nTime: {obs.time:.0f} s\n"
                f"Your notes so far (the robot has moved since):\n" + ("\n".join(self.memory) or "(none)") + "\n"
                f"Robot: {status}")
        new = self.human[self.handled_n:]
        old = self.human[:self.handled_n][-3:]
        if old:
            text += "\nThe human said earlier (already acted on, do NOT repeat a move for it): " + \
                    "; ".join(f"{h['t']:.0f}s: {h['text']}" for h in old)
        if new:
            text += "".join(f"\nTHE HUMAN NOW SAYS ({h['t']:.0f}s): {h['text']}" for h in new) + \
                    "\nDo what the human says; it overrides the task."
        buf = io.BytesIO()
        Image.fromarray(obs.rgb).save(buf, format="JPEG", quality=80)
        image = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()
        body = {"model": self.model, "max_tokens": self.max_tokens, "temperature": 0.2,
                "reasoning": {"enabled": False},
                "messages": [{"role": "system", "content": SYSTEM},
                             {"role": "user", "content": [{"type": "text", "text": text},
                                                          {"type": "image_url", "image_url": {"url": image}}]}]}
        t0, raw, usage, d = time.time(), "", None, {}
        try:
            req = urllib.request.Request("https://openrouter.ai/api/v1/chat/completions",
                                         data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json",
                                                  "Authorization": "Bearer " + self.key})
            r = json.loads(urllib.request.urlopen(req, timeout=12).read())
            raw = r["choices"][0]["message"]["content"] or ""
            u = r.get("usage") or {}
            usage = {"model": self.model, "prompt_tokens": u.get("prompt_tokens"),
                     "completion_tokens": u.get("completion_tokens"), "latency_s": round(time.time() - t0, 2)}
            m = re.search(r"\{.*\}", raw, re.S)
            d = json.loads(m.group(0)) if m else {}
        except Exception as e:           # no key, network or bad JSON: just look again
            raw = raw or repr(e)
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps({"t": round(obs.time, 1), "prompt": text, "reply": raw, "usage": usage}) + "\n")
        self.reply = (d if isinstance(d, dict) else {}, usage)
        self.thinking = False

    # ---------------------------------------------------------------- decisions
    def use_reply(self, obs, out):
        (d, out.usage), self.reply = self.reply, None
        if self.asked_n == len(self.human):   # this reply has read the latest message
            self.heard = False
        self.handled_was = self.handled_n
        self.handled_n = max(self.handled_n, self.asked_n)   # these messages are now acted on
        confirming = self.arrived_at is not None and self.photo_t >= self.arrived_at
        note = str(d.get("note", ""))[:150]
        # done only on a photo taken after arriving: a fresh human message is no proof (it let "hide somewhere"
        # finish at once). "Stop" from the human goes through the stop field instead.
        if d.get("done") and confirming:
            ans = d.get("answer")
            if "report" in (obs.task or "").lower() and self.last_target:    # the arena knows where it is
                ans = {"xy": self.start_frame(*self.last_target)}
            out.finish = ans if isinstance(ans, dict) else ({"answer": ans} if ans else True)
            out.cancel = True
            return
        if d.get("done"):
            note += " (done not accepted: show the target in the photo so the robot drives to it first)"
        if confirming:                   # we drove to the point and it was not it
            self.checked.append(self.last_target)
            self.arrived_at = None
            note += " (the point I drove to was not it)"
        self.memory = (self.memory + [f"{obs.time:.0f}s: {note}"])[-self.memory_len:]
        new = [h.get("text", "") for h in self.human[self.handled_was:self.asked_n] if isinstance(h, dict)]
        if new and new[-1].rstrip().endswith("?"):
            d.update(move=None, target=None, explore=False, stop=True)   # a question: answer it, don't drive
        mv_ok = isinstance(d.get("move"), list) and any(d["move"])
        if d.get("stop") and mv_ok:
            d["stop"] = False            # the small model often sends a move together with stop: the move wins
        if d.get("stop") and self.goal and self.goal[0] == "click":
            d["stop"] = False            # the human's map click is still running: the model may not cancel it
                                         # (it answered "stop, waiting" mid-drive); it ends on arrival
        if d.get("stop"):                # all done: stand still until the human speaks again
            self.stopped, self.goal, self.explore, self.pending_px = True, None, False, None
            out.cancel = True
            self.memory = (self.memory + [f"{obs.time:.0f}s: {note} (stopped, waiting for the human)"])[-self.memory_len:]
            return
        self.explore = bool(d.get("explore"))
        mv = d.get("move") if not (self.goal and self.goal[0] in ("move", "click")) else None
        if isinstance(mv, list) and len(mv) == 2 and all(isinstance(v, (int, float)) for v in mv) and any(mv):
            f, l = (max(-5.0, min(5.0, float(v))) for v in mv)
            x, y, h = obs.pose
            xy = (x + f * math.cos(h) - l * math.sin(h), y + f * math.sin(h) + l * math.cos(h))
            self.goal, self.arrived_at, self.pending_px = ("move", xy), None, None
            return
        if self.goal and self.goal[0] in ("move", "click"):
            return                       # busy with a motion or the human's map click: do not override it
        t = d.get("target")
        if isinstance(t, list) and len(t) == 2 and all(isinstance(v, (int, float)) for v in t)                 and not (abs(t[0] - 500) <= 60 and abs(t[1] - 480) <= 80):   # the model's "straight ahead" default
            u, v = min(319, max(0, t[0] * 319 / 1000)), min(239, max(0, t[1] * 239 / 1000))
            # the point itself plus the column below it: a sign or a doorway is high up, the floor under it is
            # where to drive (through a doorway that is the floor inside the room)
            self.pending_px = [[round(u), round(v)]] + [[round(u), round(v + k * (239 - v) / 12)] for k in range(1, 13)]
            out.pixel_to_map = self.pending_px

    def start_frame(self, x, y):
        x0, y0, h0 = self.start
        dx, dy = x - x0, y - y0
        return [round(dx * math.cos(h0) + dy * math.sin(h0), 2), round(-dx * math.sin(h0) + dy * math.cos(h0), 2)]

    # ---------------------------------------------------------------- loop
    def act(self, obs):
        if self.start is None:
            self.start, self.last_target = obs.pose, None
        out = Action()
        x, y = obs.pose[:2]
        if obs.human:                    # the human spoke: drop the current target, look again soon
            self.human += obs.human
            self.human_t = obs.time
            self.heard = True            # stop and ask the model first: no driving on the old plan meanwhile
            self.goal, self.arrived_at = None, None
            out.cancel = True
            self.stopped, self.pending_px, self.reply = False, None, None   # a reply asked before this message is stale
            last = obs.human[-1]
            last = last.get("text", "") if isinstance(last, dict) else str(last)
            m = re.match(r"Drive to the map point \[(-?[\d.]+), (-?[\d.]+)\]", last)
            if m:                        # a map click: the human's own command, no need to ask the model
                self.goal, self.heard, self.explore, out.cancel = ("click", (float(m[1]), float(m[2]))), False, False, False
                self.handled_n = len(self.human)
            elif last.startswith("Stop (map right click)"):
                self.heard, self.explore, self.handled_n = False, False, len(self.human)
                self.stopped = True
        if not self.human and (obs.task or "").startswith("Sandbox:"):
            return out                   # sandbox: stand still until the human gives an instruction
        if self.reply is not None and self.stopped:
            self.reply = None            # stopped by the human: the model's ideas wait for a new message
        if self.reply is not None:
            self.use_reply(obs, out)
            if out.finish:
                return out
        if self.pending_px and obs.pixels:
            p = obs.pixels[0]
            back = 0.0
            if p.get("xy") and (p.get("z") or 0) > 0.4:          # high up: take the farthest floor below it
                floor = [q for q in obs.pixels[1:] if q.get("xy") and (q.get("z") or 0) < 0.15]
                p, back = (max(floor, key=lambda q: q.get("dist_m") or 0), 0.6) if floor else (p, 0.6)
            xy = p.get("xy")
            if xy:                       # stop short of walls and of the object itself
                d = math.dist((x, y), xy)
                k = max(0.0, d - max(back, 0.3)) / d if d > 1e-6 else 0.0
                xy = [x + (xy[0] - x) * k, y + (xy[1] - y) * k]
            self.pending_px = None
            if xy and (p.get("dist_m") or 0) > FAR:
                self.memory[-1:] = [m + " (too far to be sure: exploring closer)" for m in self.memory[-1:]]
            elif xy and not any(math.dist(xy, c) < 1.0 for c in self.checked):
                self.goal, self.last_target, self.arrived_at = ("target", tuple(xy)), tuple(xy), None
        # drive
        state = obs.motion.get("state")
        if self.goal != self.goal_was:   # a new goal: the motion state still describes the old one for a moment
            self.goal_was, self.goal_t = self.goal, obs.time
        if obs.time - self.goal_t < 1.5 and state in ("reached", "blocked", "stuck"):
            state = "driving"            # stale "reached" of the previous go_to cancelled a fresh map click
        if self.goal and self.goal[0] == "target":
            if math.dist((x, y), self.goal[1]) <= NEAR or state in ("reached", "blocked", "stuck"):
                self.goal, self.arrived_at = None, obs.time + 0.5
                out.cancel = True        # stop and take a confirming photo
        elif self.goal and self.goal[0] in ("move", "click"):
            near = math.dist((x, y), self.goal[1])
            if near <= 0.2 or (state == "reached" and near <= 0.6) or state in ("blocked", "stuck"):
                if self.goal[0] == "click":
                    self.stopped = True  # the human's map click is done: wait for their next command
                self.goal, self.arrived_at = None, None
                out.cancel = True        # done the motion: stop (a model's move goes on with the task)
        elif self.goal and self.goal[0] == "wp":
            i = self.goal[1]
            if state in ("blocked", "stuck"):
                self.dead.add(i)
                self.goal = None
            elif state == "reached" or i not in self.unexplored(obs):
                self.goal = None
        if self.heard or self.stopped:   # waiting for the model to read the message, or stopped: stand still
            self.goal, self.pending_px = None, None
        elif self.goal is None and self.arrived_at is None and                 (self.explore or not (obs.task or "").startswith("Sandbox:")):
            i = self.next_waypoint(obs)
            self.goal = ("wp", i) if i is not None else None
        if self.goal and not out.cancel:
            out.go_to = list(self.goal[1] if self.goal[0] in ("target", "move", "click") else self.waypoints[self.goal[1]])
        # look
        if not self.thinking and self.pending_px is None and self.reply is None and not self.stopped:
            if obs.rgb is not None and self.photo_t == -1:
                self.photo_t, self.thinking, self.asked_n = obs.time, True, len(self.human)
                status = ("has just reached the point you showed; is the task complete now?" if self.arrived_at is not None
                          else "driving to the point the human clicked on the map" if self.goal and self.goal[0] == "click"
                          else "doing the move you asked for" if self.goal and self.goal[0] == "move"
                          else "driving to the point you showed" if self.goal and self.goal[0] == "target"
                          else "exploring" if self.goal else "standing still")
                threading.Thread(target=self.ask, args=(obs, status), daemon=True).start()
            elif obs.look.get("ready_in_s", 0) <= 0 and not out.pixel_to_map and \
                    (self.heard or self.arrived_at is None or obs.time >= self.arrived_at):
                out.look, self.photo_t = True, -1
        return out


def create_agent(config):
    return SimpleVLM(config)
