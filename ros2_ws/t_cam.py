"""Test: ask for a photo, then pixel_to_map the centre; save the photo."""
import json, sys, time
import numpy as np, rclpy
from rclpy.node import Node
from std_msgs.msg import String
from sensor_msgs.msg import Image
from PIL import Image as P
rclpy.init(); n = Node("t")
pub = n.create_publisher(String, "/arena/action", 10)
got = {}
n.create_subscription(Image, "/camera/image_raw", lambda m: got.__setitem__("rgb", np.frombuffer(bytes(m.data), np.uint8).reshape(m.height, m.width, 3)), 5)
n.create_subscription(Image, "/camera/depth", lambda m: got.__setitem__("d", np.frombuffer(bytes(m.data), np.float32).reshape(m.height, m.width)), 5)
def st(m):
    s = json.loads(m.data)
    if s["pixels"]: print("pixels", s["pixels"]); got["px"] = 1
    got["s"] = s
n.create_subscription(String, "/arena/state", st, 10)
t0 = time.time(); sent = 0
while time.time() - t0 < 8 and not got.get("px"):
    rclpy.spin_once(n, timeout_sec=0.1)
    if time.time() - t0 > 1 and sent == 0:
        pub.publish(String(data=json.dumps({"look": True}))); sent = 1
    if "rgb" in got and "d" in got and sent == 1:
        P.fromarray(got["rgb"]).save(sys.argv[1]); print("depth centre", got["d"][168, 224], got["rgb"].shape, "pose", got["s"]["pose"], "front", got["s"]["front_m"])
        pub.publish(String(data=json.dumps({"pixel_to_map": [[224, 168]]}))); sent = 2
