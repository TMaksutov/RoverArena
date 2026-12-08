"""
Sandbox: one robot with an agent on a map; you chat with it and click the map (start.bat / web UI).

    python run_arena.py --agent agents/simple_vlm/agent.py
    python run_arena.py --map assets/scans/replica_apartment_1/map.json --spawn <point> --chat-file output/live_chat.jsonl --live

Nothing is scored: the agent waits for the human's messages (obs.human) and carries them out.
"""
import argparse
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
DEFAULT_TEXT = "Sandbox: no fixed task. Wait for the human's instructions in obs.human and carry them out."


def _path(p):
    return p if os.path.isabs(p) else os.path.join(ROOT, p)


def _load(p):
    with open(_path(p), encoding="utf-8") as f:
        return json.load(f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--agent", default="agents/simple_vlm/agent.py", help="agent file")
    ap.add_argument("--agent-config", default="{}", help="JSON config for the agent")
    ap.add_argument("--map", default="maps/office_training.json", help="map file (maps/*.json or assets/scans/*/map.json)")
    ap.add_argument("--spawn", help="spawn point of the map (default: its first one)")
    ap.add_argument("--text", default=DEFAULT_TEXT, help="standing instruction for the agent")
    ap.add_argument("--duration", type=float, default=3600, help="simulated seconds")
    ap.add_argument("--chat-file", help="live chat: JSON lines {\"to\", \"text\"} appended here reach obs.human")
    ap.add_argument("--live", action="store_true", help="write <run>/live_poses.json for the web UI")
    ap.add_argument("--inprocess", action="store_true", help="run the brain inside the sim process")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    m = _load(args.map)
    scene = m.get("scene", m)
    light = scene.get("camera_light")
    scene = {k: v for k, v in scene.items() if k != "camera_light"}
    spawn = args.spawn or next(iter(scene.get("spawn_points") or {}), "corridor_w")

    from arena.brain import make_brain
    from arena.engine import ArenaEngine, Rules
    from arena.scenes import make_scene
    engine = ArenaEngine(physics_hz=60, control_hz=10, look_cooldown_s=5.0, mode="realtime",
                         step_budget=0.2, on_timeout="repeat", rules=Rules(),
                         out_dir=_path("output"), run_name="sandbox_" + time.strftime("%Y%m%d_%H%M%S"),
                         seed=args.seed, camera_light=light, chat_file=args.chat_file, live=args.live)
    try:
        engine.load_scene(make_scene(scene))
        brain = make_brain("participant", _path(args.agent), json.loads(args.agent_config),
                           mode="inprocess" if args.inprocess else "process")
        engine.add_participant("participant", brain, spawn, (0.95, 0.6, 0.1, 1), task=args.text)
        print(f"Arena running, output -> {engine.run_dir}")
        engine.run(duration=args.duration, frame_every=5)
    finally:
        engine.close()


if __name__ == "__main__":
    main()
