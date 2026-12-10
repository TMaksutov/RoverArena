"""
YOUR FIRST ROBOT AGENT: LISTEN -> LOOK -> THINK (ask an AI) -> ACT.  Type a goal in the chat, e.g.  find the sofa
All commands and sensors are listed in docs/agents.md.
"""
import json
import math

from arena.agent_api import Action, BaseAgent
from arena.llm import think

ALLOWED = {"move", "turn", "map_click", "pixel_to_map", "finish", "report"}   # what the AI may command


class Agent(BaseAgent):
    goal = None                  # what the human wants
    memory = ""                  # my last answers

    def reset(self, info):       # runs once, at the start
        self.info = info

    def act(self, robot):        # runs 10 times a second
        if robot.collided:                                              # bumped: drive away "by hand"
            way = -0.3 if robot.front_m < 0.5 else 0.3
            return Action(linear=way * self.info["max_linear"], angular=0.3 * self.info["max_angular"])

        # 1. LISTEN
        if self.goal is None:
            self.goal = robot.task
        if robot.human:
            self.goal = robot.human[-1]["text"]
            if self.goal.lower().startswith("stop"):
                self.goal = ""
            return Action(cancel=True)
        if not self.goal:
            return Action()
        if robot.pixels and "xy" in robot.pixels[0]:                    # where the AI pointed: drive there
            place = robot.pixels[0]["xy"]
            return Action(go_to=place, report={"saw": self.goal, "xy": place})

        # 2. LOOK (when the robot stands still and the camera is ready)
        if robot.path and math.dist(robot.pose[:2], robot.path[-1]) < 0.3:
            return Action(cancel=True)                                  # close enough
        if robot.motion["state"] in ("driving", "turning", "moving"):
            return Action()
        if robot.rgb is None:
            return Action(look=robot.look["ready_in_s"] == 0)

        # 3. THINK
        middle = robot.depth[robot.depth.shape[0] // 2, robot.depth.shape[1] // 2]
        question = f"""You drive a small robot. A human told you: "{self.goal}"
Picture 1 is your camera ({robot.rgb.shape[1]}x{robot.rgb.shape[0]}). Picture 2 is your map ({robot.map.shape[1]}x{robot.map.shape[0]}): white = walls, red = you.
Free space ahead {robot.front_m} m, middle of the photo {middle:.1f} m away. Time {robot.time:.0f} s.
Pose {robot.pose}, last drive: {robot.nav["text"]}, things near: {len(robot.objects)}, places visited: {len(robot.visited)}, seen: {len(robot.seen)}.
Your last answers: {self.memory[-120:]}
Answer with ONE JSON command:
{{"move": 0.7}} drive forward, metres (negative: back)
{{"turn": 45}} turn, degrees (positive: left)
{{"pixel_to_map": [[u, v]]}} you see the goal at this pixel of picture 1
{{"map_click": [u, v]}} drive to this pixel of picture 2
{{"finish": true}} you did what the human told you
{{"report": {{"say": "..."}}}} the human is only talking, like hi: answer them"""
        answer, usage = think(question, robot.rgb, robot.map, thinking=False)
        print(f"step {robot.step}, AI says: {answer}")
        self.memory += answer + " "

        # 4. ACT
        try:
            command = {name: value for name, value in json.loads(answer).items() if name in ALLOWED}
            if command.get("move", 0) > 0 and robot.front_m < 0.8:      # never trust the AI blindly
                command = {"turn": 45}
        except (ValueError, TypeError, AttributeError):                 # not a command: do nothing
            return Action(usage=usage)
        if "finish" in command or "report" in command:
            self.goal = ""
        return Action(usage=usage, **command)
