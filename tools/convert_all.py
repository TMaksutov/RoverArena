"""Convert the office and every scan to MuJoCo scene packages in build/scenes/ (run once; ~1-2 min)."""
import glob, os, subprocess, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
jobs = [(os.path.join(ROOT, "maps", "office_training.json"), "office")] + \
       [(p, os.path.basename(os.path.dirname(p))) for p in sorted(glob.glob(os.path.join(ROOT, "assets", "scans", "*", "map.json")))]
for src, name in jobs:
    subprocess.check_call([sys.executable, os.path.join(ROOT, "tools", "world_to_mjcf.py"), src, os.path.join(ROOT, "build", "scenes", name)])
    subprocess.check_call([sys.executable, os.path.join(ROOT, "tools", "rezero.py"), os.path.join(ROOT, "build", "scenes", name)])   # (0, 0) = bottom-left of the map
