# MultiBotArena

A testbed for robot "brains" (LLM/VLM agents, classic algorithms) running on the same standard wheeled robot. Scenes are rendered with three.js; there is no physics engine.

![Sandbox page: robot camera, occupancy map and 3D view of an HSSD house](docs/screenshot.jpg)

## Getting started (Windows)

You need:

- **Python 3.10, 3.11 or 3.12** from [python.org](https://www.python.org/downloads/) (tick "Add python.exe to PATH" in the installer);
- **Google Chrome or Microsoft Edge** (Edge comes with Windows): the robot cameras are rendered in it, headless;
- optionally an **[OpenRouter](https://openrouter.ai/) API key** for the LLM agents. Without it the map clicks and
  the `map_explorer` agent still work.

No Docker, conda, GPU or internet connection needed (apart from the LLM calls).

1. Clone or download the repository:
   ```powershell
   git clone https://github.com/TMaksutov/RoverArena.git
   ```
2. **Double-click `setup.bat`** (once). It creates `.venv`, installs `requirements.txt` (numpy, pillow,
   websockets, playwright; a few dozen MB) and creates `.env` from `.env.example`.
3. Put your key in `.env`: `OPENROUTER_API_KEY=sk-or-...`.
4. **Double-click `start.bat`.** http://localhost:8080 opens in the browser.

Manual setup instead of `setup.bat` (also the way on Linux/macOS, where `start.bat` is
`.venv/bin/python -m arena.webui`; only Windows is tested):

```powershell
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
copy .env.example .env
.venv\Scripts\python -m arena.webui
```

## The sandbox page

Everything is in one place:

- a single mode, **Sandbox**: pick a map (office, Replica and ReplicaCAD apartments, HSSD houses) and an agent, chat with the robot, click on the map: left click sends the robot there, right click stops it, arrow keys drive manually;
- the robot camera as live video; the agent gets its own snapshots separately via `look`. The camera and the free 3D view are drawn by the browser itself with three.js (the library is in `arena/vendor/three`, no internet needed): the scene loads once, after that only poses are sent. Controls: WASD, Q/E rotate, R/F tilt, wheel or Z/X zoom, mouse pans and rotates, 0 for the overview, 1 to jump to the robot. Plus an occupancy map (as in ROS 2) with the robot, its trail, the `go_to` target, rooms and objects;
- log: model notes, agent tool calls (`look`, `go_to`, `pixel_to_map`, `cancel`, `finish`) with results, and arena messages;
- chat with the robot and recordings of past runs.

All on one page. Tool calls are also written to `<run>\participant\tools.jsonl`.

From the command line (for scripts and servers; no windows, you can watch the run on the `start.bat` page):

```powershell
.venv\Scripts\python.exe run_arena.py --agent agents\simple_vlm\agent.py   # sandbox in the office, chat via --chat-file
.venv\Scripts\python.exe run_arena.py --map assets\scans\replica_apartment_1\map.json --text "drive to the kitchen"
```

### How the world works

A custom lightweight world model without a physics engine (`arena/world.py`): the scene is a tree of bodies, each with a visual shape
and a collision shape. Three things are produced from it:

- `scene3d.json` for three.js: the browser uses it to draw the 3D view and the robot camera on the page, and headless Chrome
  (or Edge) renders photos for the agent (`look`), on the GPU if available, otherwise on the CPU;
- a 2 cm obstacle grid at rover height: the rover bumps into walls and furniture using it;
- a 5 cm occupancy map that the agent receives.

The rover follows commands exactly, with acceleration limits. A step that would push it deeper into a wall, furniture
or another robot is cancelled: the rover stops and the bumper triggers.

### Rates

`physics_hz` 60 is the motion step; `control_hz` 10 is commands and pose; the camera is on request only
(`Action(look=True)`), after a photo wait `look_cooldown_s` = 5 s for the next one (driving is allowed); `camera_hz` > 0
enables a periodic camera.
`mode`: `"realtime"` (the brain must answer within `step_budget` = 0.2 s, otherwise `on_timeout`: `"repeat"` repeats the last command, `"stop"` stops) or `"lockstep"` (the simulation waits for the brain up to `action_timeout`).


## Environment notes

- A participant who runs only their brain remotely (no simulator) needs just `requirements-client.txt`.
- `environment.yml` is an alternative conda-forge environment (`micromamba create -p .venv -f environment.yml`);
  `start.bat` handles both layouts.

## Architecture

```
run_arena.py            launch from a JSON config
arena/
  agent_api.py          body <-> brain contract: Observation, Action, Message, BaseAgent
  robot.py              WheeledRobot, the single body: motion, first-person camera, bumper, front_m
  world.py              world model: bodies, shapes for three.js and for collisions, obstacle grids
  brain.py              brain hosting: ProcessBrain (own process per agent) and InProcessBrain (debugging)
  engine.py             fixed-rate motion, control ticks, map and go_to,
                        frame and log recording, ground-truth coordinates only on the server side
  scenes/office.py      procedural office: corridor, 4 rooms, doors, furniture, signs, textures
  scenes/mesh_scene.py  your 3D scan (GLB or OBJ) instead of the office
  render3.py, web/      robot cameras: three.js in headless Chrome
  navmap.py             built-in go_to: A* on the map with wall clearance
  webui.py, webui.html  the single start.bat page: sandbox with camera, map, log, chat
agents/
  simple_vlm/           default agent: waypoint patrol via go_to, a VLM looks at photos
  map_explorer/         map example: explores the room via go_to, prints an ASCII grid
  llm_agent_template/   LLM/VLM template: photo on request + annotated ASCII map, the model picks go_to / turn / move
```

**What the brain sees:** camera photos on request (RGB + depth), its pose every tick `obs.pose = (x, y, yaw)`, motion state `obs.motion`, distance to the obstacle ahead `obs.front_m`, the bumper, where it has already driven (`obs.visited`) and what has already appeared in photos (`obs.seen`), and the task text. The brain returns `Action(linear, angular, go_to, turn, move, cancel, look, pixel_to_map, report, usage)`.

**Map at startup.** Before the first tick each brain receives the scene map: everything solid 8–45 cm above the floor.

- Files are in `info["map_dir"]`; a remote client gets the map in `reset.info.map`.
- `map.pgm` + `map.yaml`: occupancy grid in ROS `map_server` format, 5 cm per cell. Pixels: 0 occupied, 254 free, 205 unknown.
- `map_points.npy` / `.csv`: point cloud `x, y` of wall and furniture surfaces.
- The coordinate system is shared with `obs.pose`: meters, `x` east, `y` north, `yaw` counterclockwise.

Converting the map into an LLM-friendly form is up to participants. Example: `arena.mapdata.to_ascii` draws the grid like Excel, columns A.. and rows 1...

`Action(go_to=[x, y])`: the built-in A* planner drives to the point by itself, progress is in `obs.nav`. It is optional; you can steer with velocities. Settings are in the `nav_map` section of the config: `enabled`, `resolution`, `go_to`, `go_to_speed`.

**Your own agent:** copy a folder from `agents/`, implement `act(obs) -> Action`, and it appears in the agent list on the page. Each agent runs in its own process: its own memory, its own models, and a crash does not bring down the arena.

## Maps

A map is a JSON file in `maps/` (chosen on the page or with `--map`). Example for your own scan: `maps/my_scan_example.json`.

## LLM agent

`agents/simple_vlm` is the default agent: the robot patrols the map by waypoints on its own (a grid of free spots on the map, `go_to`), and the model acts as its eyes. On each photo the model writes a note and can point at a spot in the frame; `pixel_to_map` converts it to map coordinates and the robot drives there. A "done" answer is accepted only after a confirmation photo at the spot. The model is `mistralai/ministral-3b-2512` via OpenRouter: 3B with vision, about 2-3 GB in 4-bit quantization, fits comfortably on an 8 GB Jetson. The agent stays put until a human writes to it. The key is in `.env` (`OPENROUTER_API_KEY=...`, the file is not committed). Memory is the model's last 4 notes; the log is `agent\llm_log.jsonl`.

`agents/llm_agent_template` calls any OpenAI-compatible model (OpenRouter, your own proxy, llama.cpp). `agent_config` sets `base_url`, `model` and `api_key_env`, the name of the environment variable holding the participant's key. The request runs in the background. Before each call the agent takes a photo. The model sees it plus the map as an annotated ASCII grid (where it has been, what it has seen, the camera sector) and answers with a cell to drive to (`{"go_to": "D5"}`), a turn, or a straight move; the built-in planner does the driving. Tokens and latency of each call go into `Action(usage=...)` and are written to the run log. Without a key the agent works as a stub.

## Your own 3D scan

Put the scan in `assets/scans/my_room/` and reference it in a map (`maps/*.json`) or in the `scene` block of the config:

```json
"scene": {"type": "mesh", "visual": "assets/scans/my_room/room.obj", "scale": 1.0, "y_up": true,
          "spawn_points": {"start_a": [0.5, 0.0, 0], "start_b": [-1.0, 1.0, 90]},
          "bounds": [-5, -5, 5, 5]}
```

Spawn points: `[x, y, yaw_degrees]`; in the robot config use `"spawn": "start_a"` or directly `[x, y, yaw]`.

## License

Code: MIT (see `LICENSE`). The bundled three.js is MIT as well (`arena/vendor/three/LICENSE`).

The 3D scenes in `assets/scans/` are third-party data under their own licenses (see each folder's
`LICENSE.txt` and `assets/scans/README.md`): Replica, ReplicaCAD and HSSD, **non-commercial use only
(CC BY-NC 4.0)**. This is a non-commercial research project.

## Ideas under discussion (not decided)

**Virtual clock based on tokens** (discussed 2026-12-08). Currently the model's thinking time is measured on the wall clock, so results depend on hardware and network. Idea: after each model call the simulation advances time by `input_tokens / read_speed + output_tokens / generation_speed`, and the robot keeps driving on its old command during that time. Then results don't depend on the actual GPU, and cloud APIs could be allowed.

Details:
- Count both input and images. Otherwise it pays to send a huge prompt and get a short answer.
- Speed is per model: take a speed table from Jetson measurements for the list of allowed models, so a small model is fairly faster.
- Tokenizers differ, but if speed is given per model in its own tokens, that is already accounted for.
