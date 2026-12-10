# ROS 2 in RoverArena

**ROS 2 Humble** runs natively on Windows through **RoboStack** (conda packages from the `robostack-humble`
channel), installed by `setup.bat` into `C:\r4` with `tools\micromamba.exe`, which it downloads (`MAMBA_ROOT_PREFIX=C:\n`).
The paths are short on purpose: Windows path-length limits break deep conda trees.

- RoboStack: https://robostack.github.io/GettingStarted.html
- rclpy API: https://docs.ros.org/en/humble/p/rclpy/
- QoS concepts: https://docs.ros.org/en/humble/Concepts/Intermediate/About-Quality-of-Service-Settings.html
- Map format (map_server): https://docs.ros.org/en/humble/p/nav2_map_server/ (pgm + yaml)

We use only rclpy plus standard messages: no colcon packages, no launch files, no Nav2. Each part is a plain
Python module started with `python -m`:

| Process | Module | Started by |
|---|---|---|
| simulator | `arena.sim_node` | the web UI (picking a map), or `tools/run_headless.py` |
| agent (brain) | `arena.agent_node agents/<x>.py` | the web UI (agent menu), or `tools/run_headless.py` |
| web UI | `arena.web_node` | `start.bat` |

## Running commands in the env

```powershell
$env:MAMBA_ROOT_PREFIX="C:\n"; tools\micromamba.exe run -p C:\r4 python -m arena.web_node
```

Calling `C:\r4\python.exe` directly fails (exit 127, because the env is not activated). Always go through
`micromamba run`. For multi-line Python, write a script file: inline `-c` with newlines breaks under cmd.

`ros2` CLI tools work inside the env too (`ros2 topic list`, `ros2 topic echo /arena/state`).

## Topics

The full list is in the docstring of `arena/sim_node.py`. In short:

- out: `/clock`, `/tf`, `/odom`, `/map` (latched), `/arena/info` (latched JSON), `/arena/state` (10 Hz JSON),
  `/camera/image_raw` (only after a `look`), `/arena/live/camera` + `/arena/live/view` (JPEG,
  only while subscribed)
- in: `/cmd_vel`, `/arena/action` (JSON Action), `/arena/chat`, `/arena/ui`, `/arena/view_cmd`

JSON over `std_msgs/String` keeps the interface easy to extend without building custom message packages.

## Patterns and traps

- **Latched topics** (`/map`, `/arena/info`): use the QoS `TRANSIENT_LOCAL + RELIABLE, depth 1` on **both**
  sides, or a late subscriber never gets the message.
- **One executor thread**: `rclpy.spin` runs callbacks one at a time. Slow work (an LLM call) belongs in its own
  thread: `agent_node` runs `act()` in a worker and merges the states that arrive meanwhile.
- **The sim spins by hand**: `rclpy.spin_once(self, timeout_sec=0)` between physics slices, so callbacks and
  rendering share one thread (the OpenGL context).
- **Never let a callback raise**: an exception in a callback ends `spin` and kills the node. The sim checks every
  incoming JSON and logs a bad message as an `error` tool line.
- **`get_subscription_count()`** gates expensive outputs (live JPEGs, lidar points) so headless runs don't pay
  for them.
- **Isolate tests** from a running UI with `ROS_DOMAIN_ID=77` (any number not used by the live app).
- **Stray processes**: a leftover `sim_node` or `agent_node` from an earlier run would keep publishing on the
  same topics. `web_node.clear()` kills them by command line (`wmic … terminate`) before starting new ones.
