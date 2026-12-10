"""
YOUR FIRST ROBOT AGENT: LISTEN -> LOOK -> THINK (ask an AI) -> ACT.  Type a goal in the chat, e.g.  find the sofa
All commands and sensors are listed in docs/agents.md.
"""
import math

from arena.agent_api import Action, BaseAgent
from arena.llm import think, tool

TOOLS = [  # what the AI may do
    tool("move", "drive straight; meters, negative is back", meters="number"),
    tool("turn_left", "turn left", degrees="number"),
    tool("turn_right", "turn right", degrees="number"),
    tool("pixel_to_map", "you see the goal in picture 1: drive there; u, v from 0 to 1000", u="integer", v="integer"),
    tool("map_click", "drive to a place on picture 2, the map; u, v from 0 to 1000", u="integer", v="integer"),
    tool("say", "the human is only talking, like hi: answer them", text="string"),
    tool("finish", "you did what the human told you"),
]


class Agent(BaseAgent):
    goal = None                  # what the human wants
    memory = ""                  # my last actions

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
Picture 1 is your camera. Picture 2 is your map: white = walls, red = you.
Free space ahead {robot.front_m} m, middle of the photo {middle:.1f} m away. Time {robot.time:.0f} s.
Pose {robot.pose}, last drive: {robot.nav["text"]}, things near: {len(robot.objects)}, places visited: {len(robot.visited)}, seen: {len(robot.seen)}.
You already did: {self.memory[-120:] or "nothing"}
If that already does what the human told you (one turn or move may be enough), call finish.
Call one tool."""
        name, args, usage = think(question, robot.rgb, robot.map, tools=TOOLS, thinking=False)
        print(f"step {robot.step}, AI calls {name} {args}")
        self.memory += f"{name} {args} "

        # 4. ACT
        try:
            if name in ("say", "finish"):
                self.goal = ""
                if name == "finish":
                    return Action(finish=True, usage=usage)
                return Action(report={"say": args["text"]}, usage=usage)
            if name in ("turn_left", "turn_right"):                     # for the robot + is left
                return Action(turn=abs(float(args["degrees"])) * (1 if name == "turn_left" else -1), usage=usage)
            if name == "move":
                if float(args["meters"]) > 0 and robot.front_m < 0.8:   # never trust the AI blindly
                    return Action(turn=45, usage=usage)
                return Action(move=float(args["meters"]), usage=usage)
            if name in ("pixel_to_map", "map_click"):
                height, width = (robot.rgb if name == "pixel_to_map" else robot.map).shape[:2]
                spot = [min(float(args["u"]), 999) * width / 1000, min(float(args["v"]), 999) * height / 1000]
                if name == "pixel_to_map":
                    return Action(pixel_to_map=[spot], usage=usage)     # photo point -> map place
                return Action(map_click=spot, usage=usage)              # click on the map, like a human
        except (KeyError, TypeError, ValueError):                       # strange arguments: do nothing
            pass
        return Action(usage=usage)
