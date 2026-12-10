"""RoverArena: arena for testing robot brains (LLM / classic) on a shared robot body.

Kept import-free on purpose: brain processes import only arena.agent_api.
"""

import os as _os


def _load_dotenv() -> None:
    """KEY=value lines from .env (current folder or the project root) into os.environ, if not set yet.
    Keeps API keys out of code and configs; .env is in .gitignore."""
    for folder in (_os.getcwd(), _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))):
        path = _os.path.join(folder, ".env")
        if _os.path.isfile(path):
            with open(path, encoding="utf-8") as f:
                for line in f:
                    k, sep, v = line.strip().partition("=")
                    if sep and not k.startswith("#"):
                        _os.environ.setdefault(k.strip(), v.strip().strip('"'))
            return


_load_dotenv()


# ROS 2 over UDP only (see fastdds.xml); every arena process imports this before it starts ROS
_os.environ.setdefault("FASTRTPS_DEFAULT_PROFILES_FILE", _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "fastdds.xml"))
