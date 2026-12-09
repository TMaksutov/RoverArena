"""Headless run for batches / the future benchmark server (realtime):

    python tools/run_headless.py --scene build/scenes/office --agent agents/map_explorer/agent.py \
        --task "..." --duration 120 --out output/run1

Starts arena.sim_node and arena.agent_node, waits until the robot finishes or the time is up, prints and
returns <out>/summary.json (distance, collisions, LLM usage, reports).
"""
import argparse, json, os, subprocess, sys, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ap = argparse.ArgumentParser()
ap.add_argument("--scene", default="build/scenes/office")
ap.add_argument("--agent", required=True)
ap.add_argument("--task", default="")
ap.add_argument("--spawn")
ap.add_argument("--duration", type=float, default=120)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--out", default=os.path.join(ROOT, "output", "run_" + time.strftime("%Y%m%d_%H%M%S")))
ap.add_argument("--config", default="{}")
a = ap.parse_args()
sim = [sys.executable, "-m", "arena.sim_node", "--scene", a.scene, "--duration", str(a.duration), "--out", a.out,
       "--seed", str(a.seed), "--stop-when-finished"] + (["--task", a.task] if a.task else []) + (["--spawn", a.spawn] if a.spawn else [])
env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
ps = subprocess.Popen(sim, cwd=ROOT, env=env)
time.sleep(2)
pa = subprocess.Popen([sys.executable, "-m", "arena.agent_node", a.agent, "--config", a.config], cwd=ROOT, env=env)
ps.wait()
pa.terminate()
print(open(os.path.join(a.out, "summary.json"), encoding="utf-8").read())
