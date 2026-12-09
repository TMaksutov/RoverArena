"""Render a scene package from above and from a spawn point: python tools/render_scene.py build/scenes/office out.png"""
import json, os, sys, math
import mujoco, numpy as np
from PIL import Image
d = sys.argv[1]
m = mujoco.MjModel.from_xml_path(os.path.join(d, "scene.xml"))
data = mujoco.MjData(m); mujoco.mj_forward(m, data)
meta = json.load(open(os.path.join(d, "scene.json")))
r = mujoco.Renderer(m, 480, 640)
opt = mujoco.MjvOption(); opt.geomgroup[:] = 0; opt.geomgroup[1] = 1
x0, y0, x1, y1 = meta["bounds"]
cam = mujoco.MjvCamera(); cam.type = mujoco.mjtCamera.mjCAMERA_FREE
cam.lookat[:] = [(x0 + x1) / 2, (y0 + y1) / 2, 0]; cam.distance = max(x1 - x0, y1 - y0) * 1.1; cam.elevation = -70; cam.azimuth = 90
r.update_scene(data, cam, opt); a = r.render()
sp = next(iter(meta["spawn_points"].values()))
cam2 = mujoco.MjvCamera(); cam2.type = mujoco.mjtCamera.mjCAMERA_FREE
cam2.lookat[:] = [sp["x"] + math.cos(sp["yaw"]), sp["y"] + math.sin(sp["yaw"]), 0.6]; cam2.distance = 1.0
cam2.azimuth = math.degrees(sp["yaw"]); cam2.elevation = -5
# put camera at the spawn: free camera orbits lookat, so place lookat 1 m ahead of an eye 1.0 m behind it -> eye at spawn
r.update_scene(data, cam2, opt); b = r.render()
Image.fromarray(np.concatenate([a, b], 1)).save(sys.argv[2]); print("saved", sys.argv[2])
