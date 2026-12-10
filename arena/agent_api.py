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

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


@dataclass
class Observation:
    """Everything a robot perceives during one control tick.

    Pose, bump, front_m, nav, visited and seen arrive every tick (control_hz, default 10 Hz).
    The camera works only on request: send Action(look=True) and the next obs carries
    rgb/depth; after that look is refused for look_cooldown_s (default 5 s of sim time). The map of the scene
    comes once, before the first tick: info["map_dir"] (see arena/mapdata.py).
    """

    step: int                      # control tick index (0, 1, 2, ...)
    time: float                    # simulated seconds since start
    rgb: Optional[np.ndarray]      # camera HxWx3 uint8, only on the tick after Action(look=True); else None
    depth: Optional[np.ndarray]    # depth of the same frame HxW float32 (metres); None like rgb
    collided: bool                 # bump sensor: touching something other than the floor
    task: str = ""                 # current natural-language task ("find the red chair", ...)
    pose: Optional[Tuple[float, float, float]] = None    # x, y (m), yaw (rad) in the map frame
    nav: Dict[str, Any] = field(default_factory=dict)    # go_to / turn status: state, target, remaining_m, text
    front_m: Optional[float] = None    # free distance straight ahead from the front bumper, m (5 = nothing within 5 m)
    visited: List[Tuple[float, float]] = field(default_factory=list)  # (x, y) every 0.25 m the robot drove, oldest first
    seen: List[Tuple[float, float]] = field(default_factory=list)     # centres of 0.25 m squares any photo has shown (walls stop the view)
    motion: Dict[str, Any] = field(default_factory=dict)  # compact state, every tick: state, cmd, v, w, remaining, front_m, bump
    pixels: List[Dict[str, Any]] = field(default_factory=list)  # answers to Action.pixel_to_map (only on the next tick)
    look: Dict[str, Any] = field(default_factory=dict)   # camera: {"ready_in_s": s until look works again, "error": text or None}
    objects: list = field(default_factory=list)   # [(x, y)] points on objects the robot sees right now (blue on the map)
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
    look: bool = False            # take a photo: rgb + depth arrive with the next obs (cooldown, see obs.look)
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
