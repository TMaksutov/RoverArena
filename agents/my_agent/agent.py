""" YOUR FIRST ROBOT AGENT. StepAgent listens, waits and takes photos; See docs/agents.md. """

from arena.agent_api import TOOLS, StepAgent
from arena.llm import think

# TOOLS are the robot's commands, the AI picks from them (they are in arena/agent_api.py):
#   move(meters), turn(degrees, left is +), photo_click(u, v), map_click(u, v), done(text)
# It may pick several at once; they run in that order.


class Agent(StepAgent):
    def reset(self, info):
        self.places = []            # the robot's memory is plain Python: remember what you need

    def step(self, robot):  # runs when the robot stands still and has a fresh photo
        here = (round(robot.pose[0]), round(robot.pose[1]))
        question = f"""You drive a small robot.
Picture 1 is your camera.
Picture 2 is your map: white = walls, red = you.

NOW: you are at {here}; {robot.front_m} m free ahead; last drive: {robot.nav["text"]}.
You were at: {self.places[-8:]}

HISTORY, oldest first:{self.history}

TASK
A human told you: "{self.goal}"
Commands marked (carried out) are finished: never repeat them. If they did what the human asked, only call done.
Otherwise call all the tools you need, in order. After move or turn always add done in the same answer."""
        self.places.append(here)
        calls, usage = think(question, robot.rgb, robot.map, tools=TOOLS)
        print(f"step {robot.step}, AI calls {calls}")
        return self.do(calls, usage)
