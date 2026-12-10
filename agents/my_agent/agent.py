""" YOUR FIRST ROBOT AGENT. StepAgent listens, waits and takes photos; See docs/agents.md. """

from arena.agent_api import TOOLS, StepAgent
from arena.llm import think

# TOOLS are all the commands the AI can give the robot (already defined in arena/agent_api.py):
#   move(meters)         drive straight; negative is back
#   turn(side, degrees)  turn on the spot; side is "left" or "right"
#   photo_click(u, v)    drive to a point seen in the camera photo; u, v from 0 to 1000
#   map_click(u, v)      drive to a point on the map picture; u, v from 0 to 1000
#   done(text)           stop and tell the human: an answer, a report or a question
# Every command also has saw: the AI says what is in the photo; it is shown to the human and kept in history.
# Several movements together: the AI simply calls several tools in ONE answer, for example
#   turn("right", 90), move(1), turn("left", 45), done("I am there")
# think() returns them as a list and self.do() runs them in that order, each after the one before.

RULES = """You are a small robot. A human chats with you and sometimes asks you to drive.
Picture 1 is your camera.
Picture 2 is your map: white = walls, red = you.
In every tool, "saw" is a few words on what picture 1 shows NOW, not what you saw before.
If the human only greets you or asks a question, do NOT move: only call done with your reply, e.g. "Hi!".
Move only if the human asked you to move or to find something. Never repeat commands marked (carried out).
"Go right 1 meter" means: turn right 90, then move 1. "Turn right" means only turn. "A bit" is 0.5 m.
Call all the tools you need, in order. After move or turn always add done in the same answer.
"""


class Agent(StepAgent):
    def reset(self, info):
        self.places = []            # the robot's memory is plain Python: remember what you need

    def step(self, robot):  # runs when the robot stands still and has a fresh photo
        here = (round(robot.pose[0]), round(robot.pose[1]))
        # fixed instructions first, then the values of this moment after "NOW" (the web log shows those)
        question = RULES + f"""
NOW
position: {here}
free ahead: {robot.front_m} m
last drive: {robot.nav["text"]}
places before: {self.places[-8:]}
history, oldest first:{self.history}
the human told you: {self.goal!r}"""
        self.places.append(here)
        calls, usage = think(question, robot.rgb, robot.map, tools=TOOLS)
        return self.do(calls, usage)
