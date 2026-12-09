# RoverArena (ROS 2 + MuJoCo)

A testbed for robot "brains" (LLM/VLM agents, classic algorithms) on one standard wheeled robot.
Physics and cameras: **MuJoCo**. Everything talks over **ROS 2 Humble** topics (RoboStack, native on Windows).
Branch `ros2-mujoco`, local only.

## Run

1. `setup.bat` (once): creates the ROS 2 + MuJoCo environment in `C:\r4`. Put your OpenRouter key in `.env` for LLM agents.
2. `start.bat`: converts scenes on first run (`tools/convert_all.py`), opens http://localhost:8080.
   Pick a scene and an agent, Start. Chat, click the map (right click stops), arrow keys drive.

Headless (batches, future benchmark server):
`python tools/run_headless.py --scene build/scenes/office --agent agents/map_explorer/agent.py --duration 120 --out output/run1`
writes `summary.json` (distance, collisions, LLM usage, reports).

## Parts
- `tools/world_to_mjcf.py`: scene (office, scans) -> MJCF package in `build/scenes/<name>/` (meshes, collision boxes, rover, map).
- `arena/sim_node.py`: MuJoCo simulation node (real time). Topic list in its docstring: `/clock /tf /odom /map /cmd_vel /camera/image_raw /camera/depth /arena/{info,state,action,chat,ui}`.
- `arena/agent_node.py`: runs an `agents/<name>/agent.py` (`BaseAgent.act(obs) -> Action`) as a ROS node. Any node using the same topics is a valid agent.
- `arena/web_node.py` + `webui.html`: the web UI. `arena/navmap.py`: A* `go_to`. `arena/world.py`, `arena/scenes/`: used only by the converter.

## Later
Dockerfile for the server, benchmarking server (sequential headless runs, fixed seeds), remaining Jazzy/Nav2 options, lockstep mode.
