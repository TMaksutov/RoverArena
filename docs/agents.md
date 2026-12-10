# Writing an agent (brain)

An agent sees what a real robot would see: the camera on request, the bump sensor, its pose in the map, the
map (once), the task and the human's chat messages. It never sees ground truth: object positions, the web
map's blue lidar points or scores.

## Option A: `act(obs) -> Action` (simplest)

Make `agents/<name>/agent.py` with a `create_agent(config)` function or a class `Agent(BaseAgent)`:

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

- **Observation**: `pose`, `collided`, `front_m`, `motion`, `nav`, `visited`, `seen`, `look`, `pixels`,
  `human`, and `rgb`/`depth` (only on the state that follows a `look`).
- **Action**: `linear`/`angular` (held until the next action), `go_to` [x, y] (A* planner), `turn` (degrees),
  `move` (metres), `cancel`, `look` (5 s cooldown), `pixel_to_map` [[u, v], …] (photo pixel → map x, y),
  `report`, `finish`, `usage` (token counts for the logs).

The sim checks every action. A malformed field is skipped and logged as an `error` tool line, so it never
crashes the run.

The agent has what the human has on the web page: `obs.map` is the same map picture, `obs.objects` the blue
dots, `obs.path` the green path, and `Action(map_click=[u, v])` clicks on that picture to drive there.

Everything an agent can do and sense:

```
  COMMANDS  Action(...)                        SENSORS  robot....
    move=0.5       drive 0.5 m (-0.5 = back)     rgb      photo (only right after look=True)
    turn=45        turn 45 degrees (+ = left)    depth    distance to every point of the photo, m
    linear=0.2     drive by hand, m/s            front_m  free space ahead, m
    angular=0.8    spin by hand, rad/s           collided True when touching something
    go_to=[x, y]   drive to a place on the map   pose     where you are: x, y, direction
    cancel=True    stop now                      motion   what the wheels are doing now
    look=True      take a photo                  nav      result of the last go_to / move / turn
    pixel_to_map   photo point -> map place      pixels   answer to pixel_to_map
    map_click      click on the map picture      map      the map picture, like on the web page
                                                 objects  points on things around you
                                                 path     the way go_to is driving now
    report={...}   tell the judges something     look     seconds until the camera is ready
    finish=...     "I am done"                   human    new chat messages
    usage={...}    log what the AI call cost     visited  places you drove through
                                                 seen     places your photos have shown
                                                 task, time, step
  AT THE START  info: a folder for your memory, camera size, speed limits, the map files
```

Template: `agents/my_agent/agent.py`, the only agent. It uses every command, sensor and start-up value at least
once (see the list above), keeps a short memory, asks an AI with `think(question, photo, map, thinking=False)` from `arena/llm.py` and
does what it answers (a JSON command such as `{"turn": 45}`). Thinking on or off is the only AI setting. Copy the
folder to make your own. If you add a field to `arena/agent_api.py`, use it in the template too.

The key is read from `.env` (`OPENROUTER_API_KEY`). Never commit `.env`.

## Option B: any ROS 2 node

Subscribe to `/arena/info`, `/arena/state` and `/camera/*`, and publish `/arena/action` (JSON with the same
fields as `Action`) or `/cmd_vel`. Topic details are in the docstring of `arena/sim_node.py` and in
[frameworks/ros2.md](frameworks/ros2.md).

## Testing

- In the web UI (`start.bat`): pick the scene and the agent, then Start. Chat in the box under the left log.
- Headless: `python tools/run_headless.py --scene build/scenes/office --agent agents/<name>/agent.py --duration 120`
  writes `output/<run>/summary.json` plus `participant/log.jsonl` (each tick) and `tools.jsonl` (each command).
