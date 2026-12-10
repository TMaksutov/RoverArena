"""Load a brain (agents/<name>.py) as a module and build its agent."""
from __future__ import annotations

import importlib.util
import os
import sys

from .agent_api import BaseAgent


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
