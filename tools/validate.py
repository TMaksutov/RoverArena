"""
Run the test tasks (tests/tasks.py) and judge each one: PASS or FAIL, with the reason.

    python tools/validate.py --oracle                          # every task with a perfect solver: proves they can be passed
    python tools/validate.py --agent agents/template.py  # score an agent
    python tools/validate.py --agent ... --only 1-10,42        # some tasks
    python tools/validate.py --agent ... --show                # as the web page runs it: seen there, at real speed
    python tools/validate.py --list tests/questions.md         # the tasks as a readable list

The simulator runs inside this process and in lockstep: the world stands still while the agent thinks, and no
message can be lost, so the same actions give the same result. Only the AI model's own answers can differ from
run to run (it is asked with temperature 0 here). Results: output/validate_<agent>/results.json, one log per task.
"""
import argparse
import contextlib
import json
import math
import os
import re
import sys
import time
from types import SimpleNamespace

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "tests")]
os.environ["ROS_DOMAIN_ID"] = os.environ.get("VALIDATE_DOMAIN_ID", "77")   # never talk to a sim that is already open
os.environ.setdefault("LLM_TEMPERATURE", "0")

from tasks import TASKS, rules                                 # noqa: E402

SCENE = os.path.join(ROOT, "build", "scenes", "hssd_house_long")
STEP_SECONDS = 600          # simulated time for one message (enough to search the whole house)
STEP_CALLS = 80             # AI calls for one message


def turn_between(a, b):
    return math.degrees(math.atan2(math.sin(b - a), math.cos(b - a)))


def inside(p, area):
    return area[0] <= p[0] <= area[2] and area[1] <= p[1] <= area[3]


def oracle_agent(task):
    """A robot that knows the answers: runs each step's solution, to prove the task can be passed."""
    from arena.agent_api import Action, BaseAgent

    class Oracle(BaseAgent):
        def reset(self, info):
            self.steps, self.todo, self.sent = [s["solve"] for s in task["steps"]], [], -9.0

        def act(self, obs):
            if obs.human:
                new = list(self.steps.pop(0))
                if new and new[0][0] == "also":            # answers on the way, the trip goes on
                    print(f"[robot] says: {new[0][1]}", flush=True)
                else:
                    self.todo, self.sent = new, -9.0
                    if new and new[0][0] == "halt":
                        self.todo = []
                    return Action(cancel=True)
            if not self.todo or obs.time - self.sent < 0.5 or obs.motion.get("state") in ("driving", "turning", "moving"):
                return Action()
            verb, *args = self.todo.pop(0)
            self.sent = obs.time
            x, y, yaw = obs.pose
            if verb == "go":
                return Action(go_to=[args[0], args[1]])
            if verb == "turn":
                return Action(turn=args[0])
            if verb == "face":
                return Action(turn=turn_between(yaw, math.atan2(args[1] - y, args[0] - x)))
            if verb == "move":
                return Action(move=args[0])
            return Action(finish=args[0])
    return Oracle()


class Run:
    """One task: a fresh simulator and a fresh agent."""

    def __init__(self, task, agent_path, folder, show=False, manual=False):
        import mujoco
        from std_msgs.msg import String
        from arena.agent_node import decide, observation
        from arena.brain import load_agent
        from arena.mapview import open_map
        from arena.sim_node import SimNode
        self.mujoco, self.String, self.decide, self.observation = mujoco, String, decide, observation
        self.task = task
        x, y, yaw = task["start"]
        a = SimpleNamespace(scene=SCENE, spawn=f"{x},{y},{yaw}", task="", duration=1e9, out=folder, look_cooldown=5.0,
                            seed=0, fast=True, wait_agent=True, stop_when_finished=False)
        self.sim = SimNode(a)
        self.state, self.photo = None, None
        self.show, self.next_picture = show, 0.0
        send = self.sim.pub_state.publish
        self.sim.pub_state.publish = lambda m: (setattr(self, "state", json.loads(m.data)), show and send(m))
        self.sim.publish_photo = lambda rgb: setattr(self, "photo", rgb)
        self.manual = manual                    # a human drives (web page): no agent, the answer comes as "finish"
        self.agent = None if manual else load_agent(agent_path, {}) if agent_path else oracle_agent(task)
        self.view = open_map(self.sim.map_dir)
        if self.agent:
            self.agent.reset(self.sim.info)
        self.m, self.d = self.sim.model, self.sim.data

    def objects(self):
        return {self.m.body(b).name: self.d.xpos[b][:2].copy() for b in range(self.m.nbody)
                if self.m.body(b).name.startswith("obj")}

    def covered(self, x, y):
        """Is there something over the robot's head (furniture)?"""
        import numpy as np
        gid, group = np.zeros(1, np.int32), np.array([0, 1, 0, 0, 0, 0], np.uint8)
        h = self.mujoco.mj_ray(self.m, self.d, np.array([x, y, 0.16]), np.array([0.0, 0.0, 1.0]), group, 1,
                               self.sim.rover, gid)
        return 0 <= h < 0.9

    def tick(self):
        sim = self.sim
        self.photo = None
        sim.control_tick()
        if self.agent:
            s = self.state
            d = self.decide(self.agent, self.view, self.observation(s, self.photo if s.get("photo_t") is not None else None))
            d["step"] = s["step"]
            sim.on_action(self.String(data=json.dumps(d, default=str)))
        if not self.show:
            return sim.physics(sim.substeps)
        for _ in range(3):                             # three pictures per tick for the web page, at real speed
            sim.physics(sim.substeps // 3)
            sim.read_messages()                        # the 3D view can be turned
            sim.live_views()
            self.next_picture = max(self.next_picture + 1 / 30, time.perf_counter())
            time.sleep(self.next_picture - time.perf_counter() if self.next_picture > time.perf_counter() else 0)
        sim.physics(sim.substeps % 3)

    def step(self, spec, log):
        """Send the message, run until the answer (or its time), return what happened."""
        sim = self.sim
        before = {"pose": sim.pose(), "objects": self.objects()}
        t0, calls0, bumps0, said0 = sim.sim_time, sim.usage["calls"], sim.collisions, log.tell()
        track = {"spin": 0.0, "moved": 0.0, "path": [before["pose"]]}
        limit = spec.get("after") or spec.get("wait") or STEP_SECONDS
        sim.human_inbox.append(spec["msg"])
        still_from = None
        while sim.sim_time - t0 < limit and sim.usage["calls"] - calls0 < STEP_CALLS:
            last = sim.pose()
            self.tick()
            now = sim.pose()
            track["spin"] += abs(turn_between(last[2], now[2]))
            track["moved"] += math.dist(last[:2], now[:2])
            track["path"].append(now)
            if sim.finished and not (spec.get("after") or spec.get("wait")):
                break
            if spec.get("wait") and sim.sim_time - t0 >= limit - 2 and still_from is None:
                still_from = now
        if not spec.get("after"):                      # let it brake
            sim.physics(sim.substeps * 5)
        log.flush()
        with open(log.name, encoding="utf-8", errors="replace") as f:
            f.seek(said0)
            said = " | ".join(re.findall(r"\[robot\] says: (.*)", f.read()))
        track.update(before=before, after={"pose": sim.pose(), "objects": self.objects()}, said=said,
                     answered=sim.finished or bool(said), bumps=sim.collisions - bumps0, still_from=still_from)
        return track

    def judge(self, spec, r, home):
        """The reasons this step failed ([] = passed)."""
        start, end = r["before"]["pose"], r["after"]["pose"]
        why = []
        if not (spec.get("after") or spec.get("wait")) and not r["answered"]:
            why.append("no answer")
        for check, *a in spec["checks"]:
            if check == "reply":
                missing = [x for x in a if not re.search(x, r["said"], re.I)]
                ok, note = not missing, f"said {r['said'][:80]!r}"
            elif check == "still":
                if r["still_from"]:                            # an order to stop: still at the end
                    moved, turned = math.dist(r["still_from"][:2], end[:2]), abs(turn_between(r["still_from"][2], end[2]))
                else:
                    moved, turned = r["moved"], r["spin"]
                ok, note = moved < 0.15 and turned < 15, f"moved {moved:.1f} m, turned {turned:.0f}"
            elif check == "turn":
                got = turn_between(start[2], end[2])
                ok, note = abs(turn_between(math.radians(a[0]), math.radians(got))) <= 30, f"turned {got:.0f}"
            elif check == "spin":
                ok, note = r["spin"] >= a[0], f"turned {r['spin']:.0f} in total"
            elif check == "shift":
                dx, dy, h = end[0] - start[0], end[1] - start[1], start[2]
                ahead, left = dx * math.cos(h) + dy * math.sin(h), -dx * math.sin(h) + dy * math.cos(h)
                ok, note = math.hypot(ahead - a[0], left - a[1]) <= 0.35, f"ahead {ahead:.1f}, left {left:.1f}"
            elif check == "moved":
                ok, note = r["moved"] >= a[0], f"drove {r['moved']:.1f} m"
            elif check == "nobump":
                ok, note = r["bumps"] == 0, f"{r['bumps']} bumps"
            elif check == "in":
                ok, note = any(inside(end, area) for area in a), f"ended at ({end[0]:.1f}, {end[1]:.1f})"
            elif check == "near":
                d = math.dist(end[:2], a[:2])
                ok, note = d <= a[2], f"ended {d:.1f} m away"
            elif check == "back":
                d = math.dist(end[:2], home[:2])
                ok, note = d <= a[0], f"ended {d:.1f} m from the start"
            elif check == "under":
                ok = any(inside(end, area) for area in a) and self.covered(end[0], end[1])
                note = f"ended at ({end[0]:.1f}, {end[1]:.1f}), not under it"
            elif check == "push":
                name = next(n for n in r["after"]["objects"] if a[0] in n)
                d = math.dist(r["before"]["objects"][name], r["after"]["objects"][name])
                ok, note = d >= a[1], f"pushed {d:.2f} m"
            elif check == "visit":
                seen = sum(any(inside(p, area) for p in r["path"]) for area in a[1:])
                ok, note = seen >= a[0], f"visited {seen} of {a[0]}"
            else:
                raise ValueError(f"unknown check {check}")
            if not ok:
                why.append(f"{check}: {note}")
        return why


class Tee:
    """--show: what goes to the task's log goes to the web page too."""

    def __init__(self, *files):
        self.files = files

    def write(self, text):
        for f in self.files:
            f.write(text)

    def flush(self):
        for f in self.files:
            f.flush()


def run_task(task, agent_path, out, show=False, manual=False):
    folder = os.path.join(out, f"task_{task['id']:03d}")
    os.makedirs(folder, exist_ok=True)
    t0 = time.time()
    if show:
        print(f"--- task {task['id']}: passes when {rules(task)}", flush=True)
    with open(os.path.join(folder, "log.txt"), "w", encoding="utf-8") as log:
        out_to = Tee(log, sys.stdout) if show else log
        with contextlib.redirect_stdout(out_to), contextlib.redirect_stderr(out_to):
            why, calls = run_in(task, agent_path, folder, log, show, manual)
    return {"id": task["id"], "kind": task["kind"], "msg": task["steps"][0]["msg"], "passed": not why, "why": why,
            "calls": calls, "seconds": round(time.time() - t0, 1)}


def run_in(task, agent_path, folder, log, show, manual):
    why, calls, run = [], 0, None
    try:
        run = Run(task, agent_path, folder, show, manual)
        run.tick()                                 # the agent starts, nothing to do yet
        home = run.sim.pose()
        for i, spec in enumerate(task["steps"]):
            r = run.step(spec, log)
            why += [(f"step {i + 1}: " if len(task["steps"]) > 1 else "") + w for w in run.judge(spec, r, home)]
        calls = run.sim.usage["calls"]
    except Exception as error:                     # a crash is a failed task, not a stopped run
        import traceback
        traceback.print_exc()
        why.append(f"crash: {type(error).__name__}: {error}")
    finally:
        if run:
            run.sim.log_f.close()
            run.sim.tools_f.close()
            run.sim.destroy_node()
    return why, calls


def numbers(text):
    out = set()
    for part in text.split(","):
        a, _, b = part.partition("-")
        out.update(range(int(a), int(b or a) + 1))
    return out


def describe(path):
    """The tasks as markdown."""
    lines = ["# The 100 test tasks", "", "Made from tests/tasks.py by `python tools/validate.py --list`: do not edit.",
             "Start = where the robot is (x, y in metres, yaw in degrees, 0 = right on the map). On the web page pick the",
             "task in the menu above the map: the robot starts there, does it and gets PASS or FAIL. **Run all** does",
             "all of them. Every message needs an answer unless a time is given.", "",
             "| # | start | message | passes when |", "|---|---|---|---|"]
    for t in TASKS:
        msgs = [(f"{i + 1}. " if len(t["steps"]) > 1 else "") + s["msg"]
                + (f" *(next message {s['after']} s later)*" if s.get("after") else "") for i, s in enumerate(t["steps"])]
        x, y, yaw = t["start"]
        lines.append(f"| {t['id']} | ({x}, {y}) {yaw}° | {'<br>'.join(msgs)} | {rules(t).replace('|', chr(92) + '|')} |")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"{len(TASKS)} tasks -> {path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--agent", help="agent file to score")
    ap.add_argument("--oracle", action="store_true", help="run the built-in perfect solver")
    ap.add_argument("--only", help="task numbers, e.g. 1-10,42")
    ap.add_argument("--kind", help="only this kind of task (chat, see, drive, go, find, ...)")
    ap.add_argument("--out", help="folder for logs and results.json")
    ap.add_argument("--show", action="store_true", help="show the run on the web page (it starts this itself)")
    ap.add_argument("--manual", action="store_true", help="with --show: a human does the tasks on the web page")
    ap.add_argument("--list", metavar="FILE", help="write the tasks as markdown and stop")
    a = ap.parse_args()
    if a.list:
        return describe(a.list)
    if bool(a.agent) + a.oracle + a.manual != 1 or (a.manual and not a.show):
        ap.error("give --agent FILE, --oracle, or --manual --show")
    if not os.path.isdir(SCENE):
        sys.exit(f"no scene at {SCENE}: build it first (setup.bat)")
    tasks = [t for t in TASKS if (not a.only or t["id"] in numbers(a.only)) and (not a.kind or t["kind"] == a.kind)]
    agent = a.agent and os.path.abspath(a.agent)
    name = "oracle" if a.oracle else "manual" if a.manual else os.path.splitext(os.path.basename(agent))[0]
    out = os.path.abspath(a.out or os.path.join(ROOT, "output", "validate_" + name))
    os.makedirs(out, exist_ok=True)

    import arena                                                # noqa: F401  (reads .env)
    import rclpy
    from arena.llm import LOCAL_URL, is_local
    if agent and is_local():
        import urllib.request
        url = os.environ.get("LLM_URL", LOCAL_URL).rstrip("/").removesuffix("/v1") + "/health"
        try:
            urllib.request.urlopen(url, timeout=3)
        except OSError:
            sys.exit("the local AI server does not answer: start local_llm.bat first")
    rclpy.init()
    results = []
    try:
        for t in tasks:
            r = run_task(t, agent, out, a.show, a.manual)
            results.append(r)
            print(f"{'PASS' if r['passed'] else 'FAIL'} {r['id']:3d} [{r['kind']}] {r['msg']}"
                  + ("" if r["passed"] else "  -- " + "; ".join(r["why"])), flush=True)
            with open(os.path.join(out, "results.json"), "w", encoding="utf-8") as f:
                json.dump({"agent": name, "passed": sum(x["passed"] for x in results), "run": len(results),
                           "tasks": results}, f, indent=1)
    finally:
        rclpy.shutdown()
    kinds = {}
    for r in results:
        kinds.setdefault(r["kind"], []).append(r["passed"])
    print("\n" + "  ".join(f"{k} {sum(v)}/{len(v)}" for k, v in kinds.items()))
    print(f"{name}: {sum(r['passed'] for r in results)} of {len(results)} passed  ->  {out}")


if __name__ == "__main__":
    main()
