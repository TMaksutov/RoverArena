# Writing an agent (brain)

An agent sees what a real robot would see: the camera on request, the bump sensor, its pose in the map, the
map (once), the task and the human's chat messages. It never sees ground truth: object positions, the web
map's blue lidar points or scores.

## Submitting: one file

You submit **one Python file** with a class `Agent(StepAgent)` or `Agent(BaseAgent)`. Rules:

- Imports: the Python standard library, `numpy`, `PIL`, `arena.agent_api`, `arena.llm` and `arena.mapdata` (reads the map). Nothing else.
- Ask the AI only with `think()` from `arena.llm`. There is no other internet access.
- No containers, no ROS knowledge needed: the server runs your file.

Check your file before you send it: `python tools/check_agent.py agents/<name>.py`.

For organisers: the check only reads the imports. It does not stop harmful code, so the server must run each
submission isolated (a container with no internet except the AI calls, without `.env` or the scene files
readable by the agent). That server is not built yet.

## The easy way: `StepAgent`

Write only `step(robot)`. It runs when there is something to decide: the human gave a goal, the robot stands still,
all commands are done and there is a fresh photo. `StepAgent` listens to the chat (a "stop" message halts the
robot; "stop on the carpet" goes to your agent as a goal), keeps `self.goal`, runs the commands one after another, stops on a bump and takes photos.
A new message during a trip also calls `step()`, while the robot keeps driving: an answer with only `say` is told
to the human and the trip goes on; any other command replaces the trip.
It remembers nothing for you: `self.events` holds only what happened since your last `step()` (human messages,
commands that ran, why one failed). Memory is your agent's job.

The AI answers with one or **several** tool calls; `return self.do(calls, usage)` runs them in order. The tool list is `TOOLS` from `arena.agent_api`; the commands:

| tool | arguments | what it does |
|---|---|---|
| `move` | direction, meters | forward, back, left or right (for left/right it turns first); shortened to the room there is ahead |
| `turn` | side, degrees | side is "left" or "right" |
| `photo_click` | u, v (0–1000) | drive to a point seen in the photo |
| `map_click` | x, y (metres) | drive to a point on the map, read from its grid lines |
| `say` | text | stop, tell the human, report the task as finished (a question to the human also ends the task) |

Every tool also has `saw`: what the AI sees in the photo. It is logged; remembering it is up to your agent.

If a drive is blocked or the robot bumps, the rest of the commands is dropped and `step` runs again; only a place
that cannot be reached in a list of several `map_click` places is skipped.

## Full control: `act(obs) -> Action`

```python
from arena.agent_api import Action, BaseAgent

class Agent(BaseAgent):
    def reset(self, info):            # once: info["map_dir"], camera size, limits, task, agent_dir
        self.asked = False

    def act(self, obs):               # every state (10 Hz); a slow act() just skips states, nothing is lost
        if not self.asked:
            self.asked = True
            return Action(go_to=[2.0, 1.5])
        if obs.nav.get("state") == "reached":
            return Action(finish={"xy": list(obs.pose[:2])})
        return Action()               # a zero Action does not stop a running go_to
```

`arena/agent_node.py` runs it as a ROS 2 node. It shows up in the web UI agent list as soon as the file
exists. See the field comments in `arena/agent_api.py`:

- **Observation**: `pose`, `collided`, `bumped` ("front"/"back"), `lidar` ([x, y] points on movable things), `front_m`, `unreachable` ([[x, y]] of the last go_to if it failed: a red dot), `motion`, `nav`, `look`, `pixels`,
  `human`, and `rgb` (only on the state that follows a `look`).
- **Action**: `linear`/`angular` (held until the next action), `go_to` [x, y] (A* planner), `turn` (degrees),
  `move` (metres), `cancel`, `look` (5 s cooldown), `pixel_to_map` [[u, v], …] (photo pixel → map x, y),
  `report`, `finish`, `usage` (token counts for the logs).

The sim checks every action. A malformed field is skipped and logged as an `error` tool line, so it never
crashes the run.

The agent has what the human has on the web page: `obs.map` is the same map picture, `obs.path` the green path,
and `Action(map_click=[u, v])` clicks on that picture to drive there.

The map picture for your AI is yours to improve, all inside your agent file. The floor plan comes with `reset`, the
rest with every step; `map_click` takes metres, so any picture works if its grid is right:

```python
import numpy as np
from PIL import Image, ImageDraw
from arena.mapdata import load_map

def reset(self, info):
    image, meta, _ = load_map(info["map_dir"])      # white = floor, black = walls
    self.floor = Image.fromarray(image).convert("RGB")
    self.res, (self.x0, self.y0) = meta["resolution"], meta["origin"][:2]

def my_map(self, robot):
    picture = self.floor.copy()
    u = (robot.pose[0] - self.x0) / self.res                    # metres -> pixels
    v = picture.height - (robot.pose[1] - self.y0) / self.res
    ImageDraw.Draw(picture).ellipse([u - 5, v - 5, u + 5, v + 5], fill=(255, 0, 0))
    return np.asarray(picture)                                  # give this to think()
```

The robot gives you no list of objects, no places you have been and nothing you have seen: finding and remembering
is your job. Keep it in plain Python variables.

Everything an agent can do and sense:

```
  COMMANDS  Action(...)                        SENSORS  robot....
    move=0.5       drive 0.5 m (-0.5 = back)     rgb      photo (only right after look=True)
    turn=45        turn 45 degrees (+ = left)
    linear=0.2     drive by hand, m/s            front_m  free space ahead, m
    angular=0.8    spin by hand, rad/s           collided True when touching something
    go_to=[x, y]   drive to a place on the map   pose     where you are: x, y, direction
    cancel=True    stop now                      motion   what the wheels are doing now
    look=True      take a photo                  nav      result of the last go_to / move / turn
    pixel_to_map   photo point -> map place      pixels   answer to pixel_to_map
    map_click      click on the map picture      map      the map picture, like on the web page
                                                 path     the way go_to is driving now
    report={...}   tell the judges something     look     seconds until the camera is ready
    finish=...     "I am done"                   human    new chat messages
    usage={...}    log what the AI call cost
                                                 task, time, step
  AT THE START  info: a folder for your memory, camera size, speed limits, the map files
```

## The example agents and the AI

Template: `agents/my_agent.py`, a `StepAgent` with five tools. Copy the file to make your own: every `.py` file in
`agents/` appears in the web page's agent menu.

The AI is asked with standard LLM tool calling:

```python
from arena.llm import think, tool

TOOLS = [tool("turn", "turn; left is positive, right is negative", degrees="number"), tool("say", "tell the human and stop", text="string")]
calls, usage = think("turn to the door", obs.rgb, tools=TOOLS, thinking=False)
```

You choose the tools and the question. Thinking on or off is the only AI setting: the model is the same for
everyone (thinking is much slower). For practice at home, `.env` says where the model runs: OpenRouter
(`OPENROUTER_API_KEY`) or your own GPU (`LLM=local`, see the README). Never commit `.env`.

## Other ROS 2 nodes (local experiments, not accepted as a submission)

Subscribe to `/arena/info`, `/arena/state` and `/camera/*`, and publish `/arena/action` (JSON with the same
fields as `Action`) or `/cmd_vel`. Topic details are in the docstring of `arena/sim_node.py` and in
[frameworks/ros2.md](frameworks/ros2.md).

## Testing

- In the web UI (`start.bat`): pick the scene and the agent, then Start. Chat in the box under the left log.
- Headless: `python tools/run_headless.py --scene build/scenes/office --agent agents/<name>.py --duration 120`
  (add `--fast`: quicker than real time, and the world stands still while your agent thinks)
  writes `output/<run>/summary.json` plus `participant/log.jsonl` (each tick) and `tools.jsonl` (each command).
- Score: `python tools/validate.py --agent agents/<name>.py` runs the 100 tasks of `tests/tasks.py` in the
  long house and prints PASS or FAIL with the reason (`--only 1-10`, `--kind find`; logs in `output/validate_<name>/`).
  [tests/questions.md](../tests/questions.md) lists the tasks. The template passed 51 of 100 (Qwen3.5-4B Q8).
