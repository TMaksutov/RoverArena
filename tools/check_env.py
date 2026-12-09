"""Check the environment: a ROS 2 node starts and MuJoCo renders RGB + depth offscreen.  python tools/check_env.py"""
import numpy as np, mujoco, rclpy
rclpy.init(); n = rclpy.create_node("t"); print("ros node ok, mujoco", mujoco.__version__); rclpy.shutdown()
m = mujoco.MjModel.from_xml_string('<mujoco><worldbody><light pos="0 0 3"/><geom type="plane" size="2 2 .1"/><body pos="0 0 .3"><freejoint/><geom type="box" size=".2 .2 .2" rgba="1 0 0 1"/></body></worldbody></mujoco>')
d = mujoco.MjData(m); mujoco.mj_forward(m, d)
r = mujoco.Renderer(m, 240, 320); r.update_scene(d); img = r.render(); r.enable_depth_rendering(); r.update_scene(d); dep = r.render()
print("rgb", img.shape, img.mean(), "depth", dep.min(), dep.max())
