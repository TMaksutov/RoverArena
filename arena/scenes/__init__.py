"""Scene registry. A scene config is a dict: {"type": "office" | "mesh", ...params}."""
from .base import Scene, SceneInfo, SceneObject, SpawnPoint


def make_scene(cfg: dict) -> Scene:
    cfg = dict(cfg or {"type": "office"})
    kind = cfg.pop("type", "office")
    if kind == "office":
        from .office import OfficeScene
        return OfficeScene(**cfg)
    if kind == "mesh":
        from .mesh_scene import MeshScene
        return MeshScene(**cfg)
    raise ValueError(f"unknown scene type {kind!r}")


__all__ = ["Scene", "SceneInfo", "SceneObject", "SpawnPoint", "make_scene"]
