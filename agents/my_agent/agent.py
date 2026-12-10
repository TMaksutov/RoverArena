""" YOUR FIRST ROBOT AGENT. StepAgent listens, waits and takes photos; See docs/agents.md. """

import math

from arena.agent_api import TOOLS, StepAgent
from arena.llm import think

# TOOLS are all the commands the AI can give the robot (already defined in arena/agent_api.py):
#   move(direction, meters)  drive forward, back, left or right (for left/right it turns first)
#   turn(side, degrees)  turn on the spot; side is "left" or "right"
#   photo_click(u, v)    drive to a point seen in the camera photo; u, v from 0 to 1000
#   map_click(x, y)      drive to a point on the map picture; x, y in metres, as its grid lines say
#   say(text)            stop and tell the human: an answer, a report or a question
# Every command also has saw: the AI says what is in the photo; it is shown to the human.
# Several movements together: the AI simply calls several tools in ONE answer, for example
#   move("right", 1), turn("left", 45), say("I am there")
# Several places on the map, visited in this order:
#   map_click(3, 7), map_click(14, 5), map_click(22, 3), say("I visited them")
# think() returns them as a list and self.do() runs them in that order, each after the one before.
#
# Want a better map? Everything arrives in this one file: robot.map (a ready picture), robot.pose, robot.lidar,
# robot.unreachable and, in reset(), info["map_dir"] with the floor plan (map.png, map.yaml). Change robot.map
# with PIL, or draw a new picture, and give that one to think(). map_click takes metres, so it stays right as
# long as the grid on your picture does.

RULES = """You are a small robot. A human chats with you and sometimes asks you to drive.
Picture 1 is your camera.
Picture 2 is your map: white = floor, black = walls, grey = outside, red arrow = you, blue = things your lidar sees, thin lines = x and y in metres.
A red dot on the map is a place you could not reach: do not click there again.
In every tool, "saw" is a few words on what picture 1 shows NOW, not what you saw before.
If the human only greets you or asks a question, do NOT move: only call say with your reply.
Do what the last "human:" line of your memory asks.
Move only if the human asked you to move or to find something. Never repeat commands that are carried out.
Call all the tools you need, in order; for several rooms or places call map_click several times in one answer, each far from the others. Use move and turn only when the human says how to move. To go around furniture, call map_click once, on free floor on its other side.
say ends the task. After move or turn, or when going to places the human named, add say in the same answer.
To find or look for something, do NOT call say, move or turn: call exactly one map_click, to a place you have not been to yet. You are asked again there, with a new picture 1. Call say only when picture 1 shows the thing, or you have been everywhere.
Examples of one answer (use your own numbers):
"drive a bit and look left" = move(forward, 1), turn(left, 90), say
"visit three rooms" = map_click(room 1), map_click(room 2), map_click(room 3), say
"find a ball" = map_click(a room you have not seen), and no say
"go around the table" = map_click(white floor behind the table), say
"""


class Agent(StepAgent):
    def reset(self, info):
        self.memory = []            # remembering is YOUR job: places, objects, whatever helps

    def step(self, robot):  # runs when the robot stands still and has a fresh photo
        self.memory += self.events  # what happened since the last step: messages, commands, failures
        memory = "\n".join(self.memory[-30:])
        # robot.pose is (x, y, yaw) as in ROS 2: yaw 0 = +x (right on the map), counter-clockwise; convert as you like
        # fixed instructions first, then the values of this moment after "NOW"
        question = RULES + f"""
NOW
position: ({round(robot.pose[0])}, {round(robot.pose[1])})
direction: {round(math.degrees(robot.pose[2]))} degrees (0 = right on the map, 90 = up)
free ahead: {robot.front_m} m{f' (bumped from {robot.bumped})' if robot.bumped else ''}
memory, oldest first:
{memory}"""
        calls, usage = think(question, robot.rgb, robot.map, tools=TOOLS)
        if calls and calls[0][1].get("saw"):                       # remember what was where
            self.memory.append(f"OLD view, not picture 1, facing {round(math.degrees(robot.pose[2]))} degrees: {calls[0][1]['saw']}")
        return self.do(calls, usage)
