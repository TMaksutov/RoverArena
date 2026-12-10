"""
The contract between a robot body and its "brain".

This module is deliberately tiny and imports nothing from the simulator: brain modules only
depend on it (plus whatever libraries/models they want), so each agent can run
in its own isolated process today, and over the network later, without knowing
how the simulator works.

What a brain gets (competition rules): the first-person camera, the bump sensor,
the natural-language task, the map of the scene (once, at reset) and its own pose in
that map every tick. Each robot runs alone in its own
world, so there is no robot-to-robot chat. The simulator keeps the rest of the ground
truth (objects, scoring) to itself.

A brain module is any .py file that exposes either

    def create_agent(config: dict) -> BaseAgent

or a class named ``Agent`` (subclass of BaseAgent, constructed as Agent(config)).
"""
from __future__ import annotations

import math
import re
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from arena.llm import tool

# The robot's commands as AI tools: give them to think(..., tools=TOOLS) and return self.do(calls, usage).
TOOLS = [
    tool("move", "drive. direction: forward, back, left or right; for left or right the robot turns that way "
                 "by itself and then drives, so do not call turn for it", saw="string", direction="string", meters="number"),
    tool("turn", 'turn on the spot; side is "left" or "right"', saw="string", side="string", degrees="number"),
    tool("photo_click", "you see the goal in picture 1: drive there; u, v from 0 to 1000", saw="string", u="integer", v="integer"),
    tool("map_click", "drive to a place on picture 2, the map; x, y in metres, read from its grid lines. Several places: one call for each, in the order to visit them", saw="string", x="number", y="number"),
    tool("say", "talk to the human and stop: answer a greeting or question, say what you did, or ask", saw="string", text="string"),
]


# "stop", "stop now", "Stop (map right click)." halt at once; "stop on the red carpet" is a goal for the AI
HALT = re.compile(r"\s*stop\b(?!\s+(on|onto|at|in|inside|near|by|next|under|behind|beside|between|before|after)\b)", re.I)


@dataclass
class Observation:
    """Everything a robot perceives during one control tick.

    Pose, bump, front_m and nav arrive every tick (control_hz, default 10 Hz).
    The camera works only on request: send Action(look=True) and the next obs carries
    rgb; after that look is refused for look_cooldown_s (default 5 s of sim time). The map of the scene
    comes once, before the first tick: info["map_dir"] (see arena/mapdata.py).
    """

    step: int                      # control tick index (0, 1, 2, ...)
    time: float                    # simulated seconds since start
    rgb: Optional[np.ndarray]      # camera HxWx3 uint8, only on the tick after Action(look=True); else None
    collided: bool                 # bump sensor: touching something other than the floor
    lidar: list = field(default_factory=list)   # [[x, y]] where the lidar sees a movable thing now (blue on the map)
    unreachable: list = field(default_factory=list)   # [[x, y]] of the last go_to if it failed (red dot on the map)
    bumped: str = ""               # "front" or "back" while the robot is still where it bumped, else ""
    task: str = ""                 # current natural-language task ("find the red chair", ...)
    pose: Optional[Tuple[float, float, float]] = None    # x, y (m), yaw (rad) in the map frame
    nav: Dict[str, Any] = field(default_factory=dict)    # go_to / turn status: state, target, remaining_m, text
    front_m: Optional[float] = None    # free distance straight ahead from the front bumper, m (5 = nothing within 5 m)
    motion: Dict[str, Any] = field(default_factory=dict)  # compact state, every tick: state, cmd, v, w, remaining, front_m, bump
    pixels: List[Dict[str, Any]] = field(default_factory=list)  # answers to Action.pixel_to_map (only on the next tick)
    look: Dict[str, Any] = field(default_factory=dict)   # camera: {"ready_in_s": s until look works again, "error": text or None}
    path: list = field(default_factory=list)      # [(x, y)] the way go_to is driving (green on the map)
    map: Optional[Any] = None                     # the map picture, like on the web page (uint8 HxWx3)
    human: List[Dict[str, Any]] = field(default_factory=list)  # NEW messages from the human this tick: [{"t", "text"}] (keep them yourself)


@dataclass
class Action:
    """What a brain sends back. The body clamps motion to its physical limits."""

    linear: float = 0.0    # m/s, + forward / - backward
    angular: float = 0.0   # rad/s, + turn left / - turn right
    report: Optional[Dict[str, Any]] = None  # answer for the scorer, e.g. {"found": "chair", "xy": [1, 2]}
    go_to: Optional[Any] = None   # [x, y] in metres: built-in planner drives there; "stop" stops
    turn: Optional[float] = None  # degrees, + = left: rotate in place by this much (send once)
    look: bool = False            # take a photo: rgb arrives with the next obs (cooldown, see obs.look)
    move: Optional[float] = None  # metres, - = backwards: drive straight this far and stop (send once)
    cancel: bool = False          # stop go_to / turn / move right now and stand still
    finish: Any = None            # True (or an answer: {"xy": [x, y]} / "text"): "I am done", the run ends and is judged
    map_click: Optional[list] = None              # [u, v] pixel of obs.map: drive there, like a human's click
    pixel_to_map: Optional[List[List[float]]] = None  # [[u, v], ...] pixels of the LAST photo -> obs.pixels
    usage: Optional[Dict[str, Any]] = None  # your model call, for the logs: {"model", "prompt_tokens",
                                            #  "completion_tokens", "latency_s"}; send once per call

    def to_dict(self) -> dict:
        return asdict(self)


class BaseAgent:
    """Base class for brains. Override ``act``; the rest is optional."""

    def __init__(self, config: Optional[dict] = None):
        self.config = dict(config or {})

    def reset(self, info: dict) -> None:
        """Called once before the first observation.

        info keys: robot_name, agent_dir (a private folder for memory/logs),
        control_hz, camera {width, height, fov_deg}, max_linear, max_angular, seed,
        map_dir (map.pgm, map.yaml, map_points.npy/.csv; see arena/mapdata.py).
        """

    def act(self, obs: Observation) -> Action:  # pragma: no cover - abstract
        raise NotImplementedError

    def close(self) -> None:
        """Called at shutdown: persist memory, release models, etc."""


class StepAgent(BaseAgent):
    """The easy way: write only step(robot) -> Action, usually "ask the AI, then return self.do(calls, usage)".

    step() runs when there is something to decide: the human gave a goal, the robot stands still, all commands are
    done and there is a fresh photo. A new message also calls it, while the robot keeps driving: an answer with only say
    lets the trip go on, new commands replace it. This class does the rest: listens to the chat (a message starting
    with "stop" stops at once, unless it says where to stop), keeps self.goal, runs the commands one after another, stops on a bump, takes photos.
    The commands are TOOLS (above). It remembers nothing for you: self.events is only what happened since your last
    step() (what the human said, the commands that ran, why one failed). Keeping a memory is your agent's job.
    """

    def __init__(self, config: Optional[dict] = None):
        super().__init__(config)
        self.goal = None            # what the human wants; None = not read yet, "" = nothing to do
        self.events = []            # tool results and human messages since the last step()
        self._queue = []            # commands still to run
        self._short = self._saw = ""
        self._sent, self._bumped, self._sizes = None, False, {}
        self._ask, self._before = False, None    # a new message waits for the AI; the goal before it

    def step(self, robot: Observation) -> Action:  # pragma: no cover - abstract
        raise NotImplementedError

    def do(self, calls: list, usage: Optional[dict] = None) -> Action:
        """The AI's tool calls [(name, args), ...]: they run in this order, each after the one before."""
        self._queue, self._sent, self.events = [], None, []
        saw = ""
        for name, args in calls:
            said = str(args.pop("saw", ""))[:200]           # every command also says what is in the photo
            saw = saw or said
            self._queue.append((name, args))
        self._saw = saw
        return Action(usage=usage)

    def _note(self, line: str) -> None:
        self.events = (self.events + [line])[-20:]

    def _give_up(self, why: str) -> None:
        """A command failed: forget the rest and let step() decide again."""
        self._queue = []
        self._note(why)
        print(f"failed: {why}", flush=True)

    def act(self, robot: Observation) -> Action:
        bumped, self._bumped = robot.collided and not self._bumped, robot.collided
        if self.goal is None:
            self.goal = robot.task
            if self.goal:
                self._note(f"human: {self.goal}")
        if robot.human:
            text = robot.human[-1]["text"]
            self._short = ""
            self._note(f"human: {text}")
            if HALT.match(text):
                self.goal, self._queue, self._sent, self._ask = "", [], None, False
                return Action(cancel=True)
            if not self._ask:
                self._before = self.goal
            self.goal, self._ask = text, True             # keep driving until the AI has read it
        if not self.goal:
            return Action()
        if robot.pixels:                                        # the answer to photo_click: drive there
            if "xy" in robot.pixels[0]:
                self._sent = robot.time
                return Action(go_to=robot.pixels[0]["xy"])
            self._give_up("that point of the photo is not a place to drive to")
        moving = robot.motion.get("state") in ("driving", "turning", "moving")
        if moving and bumped:
            self._queue = []                                    # the web page already says "bumped"
            self._note("failed: bumped into something and stopped")
            return Action(cancel=True)
        if moving and robot.path and math.dist(robot.pose[:2], robot.path[-1]) < 0.3:
            return Action(cancel=True)                          # close enough
        if self._ask:
            if robot.rgb is None:
                return Action(look=robot.look.get("ready_in_s") == 0)
            return self._answer(robot, moving)
        if moving or (self._sent is not None and robot.time - self._sent < 0.5):   # let the command start
            return Action()
        if self._sent is not None and robot.nav.get("state") == "blocked":
            self._sent = None
            if not any(name == "map_click" for name, _ in self._queue):   # a list of places: on to the next one
                self._queue = []                                # the sim already logged why
            self._note(f"failed: {robot.nav.get('text', 'the way is blocked')}")
        if self._queue:
            if self._saw:
                print(f"sees: {self._saw}", flush=True)
                self._saw = ""
            self._sent = robot.time
            return self._command(robot, *self._queue.pop(0))
        if self._sent is not None:                              # tell the AI, so it does not do it twice
            self._sent = None
            self._note("(all of that is carried out. If it is what the human asked, now only call say)")
        if robot.rgb is None:
            return Action(look=robot.look.get("ready_in_s") == 0)
        self._size = robot.rgb.shape
        return self.step(robot)

    def _answer(self, robot: Observation, moving: bool) -> Action:
        """Ask the AI about a new message. Only say: tell it and go on with the trip; other commands: new trip."""
        self._ask = False
        queue, sent = self._queue, self._sent
        busy = moving or bool(queue)
        if busy:
            self._note("(you are still driving. If the human only asked something, call only say: the trip goes on. "
                       "New commands replace the trip.)")
        self._size = robot.rgb.shape
        action = self.step(robot)
        if not busy or self._queue is queue:                    # (a step that does not use self.do decides itself)
            return action
        if all(name == "say" for name, _ in self._queue):
            for _, args in self._queue[:1]:
                text = str(args.get("text") or "OK")
                print(f"[robot] says: {text}", flush=True)      # to the chat, without ending the task
                self._note(f"you: said {text!r} and went on")
            self.goal, self._queue, self._sent = self._before, queue, sent
        else:
            action.cancel = True                                # stop the old trip, then the new commands run
        return action

    def _command(self, robot: Observation, name: str, args: dict) -> Action:
        self._note(f"you: {name} {args}")     # only what was really started
        try:
            if name == "say":
                self.goal, self._queue = "", []
                text, note, self._short = str(args.get("text") or "OK"), self._short, ""
                return Action(finish=f"{text} (But {note}.)" if note else text)
            if name == "turn":
                side = {"left": 1, "right": -1}[str(args["side"]).lower()]     # Action.turn: + = left
                return Action(turn=side * abs(float(args["degrees"])))
            if name == "move":
                way, meters = str(args["direction"]).lower(), abs(float(args["meters"]))
                if way in ("left", "right"):                     # turn there first, then drive straight
                    self._queue.insert(0, ("move", {"direction": "forward", "meters": meters}))
                    return Action(turn=90.0 if way == "left" else -90.0)
                if way == "back":
                    return Action(move=-meters)
                free = max(0.0, round(robot.front_m - 0.2, 2))   # never trust the AI blindly
                if meters > free:                                # drive only as far as there is room
                    note = f"something is in the way, only {free:.1f} m free ahead"
                    self._note(note)
                    print(f"{'failed' if free < 0.1 else 'shortened'}: {note}", flush=True)
                    if free < 0.1:
                        self.goal, self._queue = "", []
                        return Action(finish="I cannot move forward, something is in the way.")
                    meters = free
                    self._short = note           # the answer must not claim the full drive
                return Action(move=meters)
            if name == "photo_click":                            # u, v from 0 to 1000 -> pixels
                height, width = self._size[:2]
                spot = [min(float(args["u"]), 999) * width / 1000, min(float(args["v"]), 999) * height / 1000]
                return Action(pixel_to_map=[spot])
            if name == "map_click":                              # metres, as the grid on the map says
                return Action(go_to=[float(args["x"]), float(args["y"])])
        except (KeyError, TypeError, ValueError):                # strange arguments: skip this one
            print(f"failed: strange command {name} {args}", flush=True)
        return Action()
