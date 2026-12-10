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

Template: `agents/my_agent/agent.py`, the only agent. It uses every command, sensor and start-up value at least
once (the list is at the top of the file), keeps a memory, calls an AI (OpenRouter) and reads photos. Copy the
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
