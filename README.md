# RoverArena (ROS 2 + MuJoCo)

![RoverArena: write an AI agent, let it drive](docs/banner.jpg)

![screenshot](docs/screenshot.jpg)

A testbed for robot "brains" (LLM/VLM agents, classic algorithms) on one standard wheeled robot in scanned homes.
Physics and cameras use **MuJoCo**. All the parts talk over **ROS 2 Humble** topics (RoboStack, native on Windows).

## Run

1. `setup.bat` (once): downloads micromamba, creates the ROS 2 + MuJoCo env in `C:\r4` and downloads the household
   objects (Poly Haven, CC0, about 45 MB). Put your OpenRouter key in `.env` if you want to use the LLM agents.
2. `start.bat`: converts the scenes on the first run (`tools/convert_all.py`, 1–2 min), then opens
   http://localhost:8080 and starts the long house with no agent (manual control). Pick an agent above the chat; it takes over the running robot.

### AI model: internet or local

By default the agents use OpenRouter. To run the model on your own GPU instead, put `LLM=local` in `.env`;
`start.bat` then also starts `local_llm.bat` (llama.cpp server on port 8090, model Qwen3.5-4B; it takes about
5.3 GB of GPU memory, tight but possible on a Jetson Orin Nano 8 GB). Files, outside the repository (`LLM_HOME` changes the folder, default `D:\ai-models`):

- `llama.cpp\`: a Windows CUDA release of [llama.cpp](https://github.com/ggml-org/llama.cpp/releases), both the
  `llama-*-bin-win-cuda-12.4-x64.zip` and `cudart-*` zips (12.4 still supports GTX 10-series cards).
- `Qwen3.5-4B\`: `Qwen3.5-4B-Q8_0.gguf` and `mmproj-Qwen3.5-4B-Q8_0.gguf` from
  [ggml-org/Qwen3.5-4B-GGUF](https://huggingface.co/ggml-org/Qwen3.5-4B-GGUF) (no account needed).

The menu to the right of the agent menu shows the model in use. With `LLM=local` it offers only the local model.

In the UI:
- **Map** (no agent): click to go, Ctrl+click to add more places, right click to stop. The rover drives around
  movable objects it has seen.
- **Arrow keys** (no agent): drive.
- **3D view**: drag to orbit, mouse wheel to zoom, or WASD.
- **Chat** (with an agent): the box under the left log.

Rebuild the scenes after changing the converter or the rover:

```powershell
$env:MAMBA_ROOT_PREFIX="C:\n"; tools\micromamba.exe run -p C:\r4 python tools\convert_all.py
```

Headless runs (for batches and the future benchmark server):

```powershell
$env:MAMBA_ROOT_PREFIX="C:\n"; tools\micromamba.exe run -p C:\r4 python tools\run_headless.py --scene build/scenes/office --agent agents/template.py --duration 120 --out output/run1
```

Each run writes `summary.json` (distance, collisions, LLM usage, reports) plus per-tick logs.

Add `--fast` to run faster than real time. The simulation then waits while the agent thinks, so a slow computer or AI
server does not change the result. `--duration` counts simulated seconds only.

### Score an agent

100 tasks (talking, looking, driving, finding, hiding, pushing, remembering), each with its start point and an
automatic pass rule: [tests/questions.md](tests/questions.md). On the web page, pick one in the **Test task** menu:
the robot starts at the task's point, does it with the agent chosen above the chat, and gets PASS or FAIL. **Run all**
does all 100; the **↻** button or picking a flat ends it. So far only the long house has test tasks. With **No agent (manual control)** you do the task yourself: drive, then type your
answer (or nothing) in the chat box and press Enter to be judged. Without the page:

```powershell
$env:MAMBA_ROOT_PREFIX="C:\n"; tools\micromamba.exe run -p C:\r4 python tools\validate.py --agent agents/template.py
```

`--oracle` instead of `--agent` runs a built-in perfect solver: after changing the scene, the tasks or the robot it
must still pass all 100. It does not use the AI.

## Parts

| Path | What |
|---|---|
| `arena/sim_node.py` | MuJoCo simulation node, real time; its docstring lists the ROS interface |
| `arena/agent_node.py`, `arena/agent_api.py` | run `agents/<name>.py` (`act(obs) -> Action`) as a ROS node |
| `arena/web_node.py`, `arena/webui.html` | web UI (API on :8080, video streams on :8081) |
| `arena/llm.py` | `think()`: the agents' only way to the AI model |
| `agents/template.py` | the agent to start from ([docs/agents.md](docs/agents.md)) |
| `tests/`, `tools/validate.py` | the 100 test tasks and the scorer |
| `tools/run_headless.py` | one run without the web page |
| `tools/check_agent.py` | does an agent file follow the submission rules? |
| `arena/navmap.py`, `arena/mapdata.py` | A* `go_to`, map files (ROS map_server format) |
| `tools/world_to_mjcf.py`, `tools/convert_all.py` | scene sources → MJCF packages in `build/scenes/`; (0, 0) is the bottom-left corner of each map (`tools/rezero.py`) |
| `tools/get_objects.py` | download the household objects |
| `tools/check_env.py` | quick check: a ROS node starts and MuJoCo renders offscreen |
| `tools/render_scene.py` | pictures of a converted scene, to check it |
| `arena/world.py`, `arena/scenes/` | office/scan builders, used only by the converter |

Docs: [docs/README.md](docs/README.md) covers the architecture, writing agents, and notes on MuJoCo, ROS 2 and the assets.

## Later

A Dockerfile and a benchmarking server (isolated headless runs one after another, fixed seeds), and objects and
test tasks for the other scenes.
