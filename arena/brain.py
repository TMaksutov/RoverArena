"""
Brain hosting: connects one robot body to one isolated agent module.

Transports
----------
* ``ProcessBrain``  (default) - the agent module runs in its own OS process.
  Its memory, models, crashes and imports are fully separated from the
  simulator and from other agents. Traffic is only Observation -> Action.
* ``InProcessBrain`` - same API, runs in the simulator process (easy debugging
  with breakpoints).

Both implement the tiny ``BrainHandle`` interface, so a future ``RemoteBrain``
(participant's code connecting over the internet) is just a third transport.
"""
from __future__ import annotations

import importlib.util
import multiprocessing as mp
import os
import sys
import traceback
from typing import Optional

from .agent_api import Action, BaseAgent, Observation


def load_agent(agent_path: str, config: dict) -> BaseAgent:
    """Import a brain module from a file path and build its agent."""
    agent_path = os.path.abspath(agent_path)
    agent_dir = os.path.dirname(agent_path)
    if agent_dir not in sys.path:
        sys.path.insert(0, agent_dir)       # lets an agent ship its own helper modules
    mod_name = "brain_" + os.path.splitext(os.path.basename(agent_path))[0] + f"_{os.getpid()}"
    spec = importlib.util.spec_from_file_location(mod_name, agent_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if hasattr(module, "create_agent"):
        return module.create_agent(config)
    if hasattr(module, "Agent"):
        return module.Agent(config)
    raise RuntimeError(f"{agent_path}: define create_agent(config) or class Agent")


class BrainHandle:
    """Interface the engine uses. Non-blocking by design."""

    name: str
    error: Optional[str] = None

    def start(self, info: dict) -> None: ...
    def busy(self) -> bool: ...
    def send(self, obs: Observation) -> None: ...
    def poll(self, timeout: float = 0.0) -> Optional[Action]: ...
    def close(self) -> None: ...


# --------------------------------------------------------------------- process
def _worker(agent_path: str, config: dict, conn) -> None:
    """Runs inside the child process: the agent's whole private world."""
    agent = None
    try:
        agent = load_agent(agent_path, config)
        while True:
            kind, payload = conn.recv()
            if kind == "reset":
                agent.reset(payload)
                conn.send(("ready", None))
            elif kind == "obs":
                action = agent.act(payload)
                conn.send(("action", action if action is not None else Action()))
            elif kind == "close":
                break
    except (EOFError, KeyboardInterrupt, BrokenPipeError):
        pass
    except Exception:
        try:
            conn.send(("error", traceback.format_exc()))
        except Exception:
            pass
    finally:
        if agent is not None:
            try:
                agent.close()
            except Exception:
                traceback.print_exc()


class ProcessBrain(BrainHandle):
    def __init__(self, name: str, agent_path: str, config: Optional[dict] = None):
        self.name = name
        self.agent_path = agent_path
        self.config = dict(config or {})
        self.error = None
        self._busy = False
        ctx = mp.get_context("spawn")       # same behaviour on Windows / Linux / macOS
        self._conn, child = ctx.Pipe()
        self._proc = ctx.Process(target=_worker, args=(agent_path, self.config, child),
                                 name=f"brain-{name}", daemon=True)

    def start(self, info: dict) -> None:
        self._proc.start()
        self._conn.send(("reset", info))
        if not self._conn.poll(300.0):          # model loading is warm-up, not task time
            self.error = "agent did not answer reset within 300 s"
            return
        kind, payload = self._conn.recv()
        if kind == "error":
            self.error = payload

    def busy(self) -> bool:
        return self._busy

    def send(self, obs: Observation) -> None:
        if self.error:
            return
        try:
            self._conn.send(("obs", obs))
            self._busy = True
        except (BrokenPipeError, OSError) as e:
            self.error = f"pipe closed: {e}"

    def poll(self, timeout: float = 0.0) -> Optional[Action]:
        if self.error or not self._busy:
            return None
        try:
            if not self._conn.poll(timeout):
                return None
            kind, payload = self._conn.recv()
        except (EOFError, OSError) as e:
            self.error = f"agent process died: {e}"
            return None
        self._busy = False
        if kind == "error":
            self.error = payload
            return None
        return payload

    def close(self) -> None:
        try:
            self._conn.send(("close", None))
        except Exception:
            pass
        self._proc.join(timeout=5.0)
        if self._proc.is_alive():
            self._proc.terminate()


# ------------------------------------------------------------------ in-process
class InProcessBrain(BrainHandle):
    def __init__(self, name: str, agent_path: str, config: Optional[dict] = None):
        self.name = name
        self.error = None
        self._agent = load_agent(agent_path, dict(config or {}))
        self._pending: Optional[Action] = None

    def start(self, info: dict) -> None:
        try:
            self._agent.reset(info)
        except Exception:
            self.error = traceback.format_exc()

    def busy(self) -> bool:
        return self._pending is not None

    def send(self, obs: Observation) -> None:
        if self.error:
            return
        try:
            self._pending = self._agent.act(obs) or Action()
        except Exception:
            self.error = traceback.format_exc()

    def poll(self, timeout: float = 0.0) -> Optional[Action]:
        a, self._pending = self._pending, None
        return a

    def close(self) -> None:
        try:
            self._agent.close()
        except Exception:
            traceback.print_exc()


def make_brain(name: str, agent_path: str, config: Optional[dict] = None,
               mode: str = "process") -> BrainHandle:
    if mode == "process":
        return ProcessBrain(name, agent_path, config)
    if mode == "inprocess":
        return InProcessBrain(name, agent_path, config)
    raise ValueError(f"unknown brain mode {mode!r} (use 'process' or 'inprocess')")
