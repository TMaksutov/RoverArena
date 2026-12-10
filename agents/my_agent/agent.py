"""
YOUR FIRST ROBOT AGENT.  Loop: LISTEN -> LOOK -> THINK (ask an AI) -> ACT, again and again.
Start it, then type a goal in the chat box, for example:  find the sofa

This file uses EVERYTHING the robot can do and sense. There is nothing else.

  COMMANDS  Action(...)                        SENSORS  robot....
    move=0.5       drive 0.5 m (-0.5 = back)     rgb      photo (only right after look=True)
    turn=45        turn 45 degrees (+ = left)    depth    distance to every point of the photo, m
    linear=0.2     drive by hand, m/s            front_m  free space ahead, m
    angular=0.8    spin by hand, rad/s           collided True when touching something
    go_to=[x, y]   drive to a place on the map   pose     where you are: x, y, direction
    cancel=True    stop now                      motion   what the wheels are doing now
    look=True      take a photo                  nav      result of the last go_to / move / turn
    pixel_to_map   photo point -> map place      pixels   answer to pixel_to_map
    report={...}   tell the judges something     look     seconds until the camera is ready
    finish=...     "I am done"                   human    new chat messages
    usage={...}    log what the AI call cost     visited  places you drove through
                                                 seen     places your photos have shown
                                                 task, time, step
  AT THE START  info: the map, a folder for your memory, camera size, speed limits
"""
import base64
import io
import json
import math
import os
import random
import re
import time
import urllib.request

import numpy as np
from PIL import Image

from arena.agent_api import Action, BaseAgent
from arena.mapdata import load_map


class Agent(BaseAgent):

    # ---------------- AT THE START (runs once) ----------------
    def reset(self, info):
        self.info = info
        self.map, self.map_info, _ = load_map(info["map_dir"])         # white pixels (254) are free floor
        self.memory_file = os.path.join(info["agent_dir"], "memory.txt")
        self.memory = []
        self.goal = ""
        self.task_taken = False

    # ---------------- MEMORY ----------------
    def remember(self, text):
        self.memory.append(text)                                        # short memory: a list
        with open(self.memory_file, "a", encoding="utf-8") as file:     # long memory: a file
            file.write(text + "\n")

    # ---------------- THE AI (LLM) ----------------
    def ask_ai(self, question, photo):
        picture = io.BytesIO()
        Image.fromarray(photo).save(picture, format="JPEG")
        picture = "data:image/jpeg;base64," + base64.b64encode(picture.getvalue()).decode()
        model = self.config.get("model", "mistralai/ministral-3b-2512")
        message = {"role": "user", "content": [{"type": "text", "text": question},
                                               {"type": "image_url", "image_url": {"url": picture}}]}
        request = urllib.request.Request(
            "https://openrouter.ai/api/v1/chat/completions",
            data=json.dumps({"model": model, "max_tokens": 20, "temperature": 0.2, "messages": [message]}).encode(),
            headers={"Content-Type": "application/json",
                     "Authorization": "Bearer " + os.environ.get("OPENROUTER_API_KEY", "")})  # key is in .env
        start = time.time()
        try:
            reply = json.loads(urllib.request.urlopen(request, timeout=15).read())
        except Exception as error:                                      # no key or no internet
            print("AI error:", error)
            return "", None
        usage = {"model": model, "latency_s": time.time() - start,
                 "prompt_tokens": reply["usage"]["prompt_tokens"],
                 "completion_tokens": reply["usage"]["completion_tokens"]}
        return reply["choices"][0]["message"]["content"].lower(), usage

    # ---------------- THE MAP ----------------
    def random_place(self):
        row, column = random.choice(np.argwhere(self.map == 254))       # any free pixel of the map
        size = self.map_info["resolution"]                              # metres per pixel
        x0, y0 = self.map_info["origin"][:2]                            # bottom left corner of the map
        return [x0 + column * size, y0 + (len(self.map) - row) * size]

    # ---------------- THE LOOP (runs 10 times a second) ----------------
    def act(self, robot):
        # Reflex: bumped into something? Move away from it and turn a bit, by hand.
        if robot.collided:
            away = -0.3 if robot.front_m < 0.5 else 0.3                # something ahead: go back, else forward
            return Action(linear=away * self.info["max_linear"], angular=0.3 * self.info["max_angular"])

        # 1. LISTEN
        if not self.task_taken:
            self.goal, self.task_taken = robot.task, True
        if robot.human:
            self.goal = robot.human[-1]["text"]
            self.remember("human said: " + self.goal)
            if self.goal.lower().startswith("stop"):
                self.goal = ""
            return Action(cancel=True)                                  # stop and listen
        if not self.goal:
            return Action()                                             # nothing to do: wait

        # The AI pointed at something in the last photo: now we know where it is on the map. Go there.
        if robot.pixels and "xy" in robot.pixels[0]:
            place = robot.pixels[0]["xy"]
            return Action(go_to=place, report={"saw": self.goal, "xy": place})

        # 2. LOOK (wait until the robot stands still and the camera is ready)
        if robot.motion["state"] in ("driving", "turning", "moving"):
            return Action()
        if robot.rgb is None:
            return Action(look=robot.look["ready_in_s"] == 0)

        # 3. THINK
        height, width = robot.depth.shape
        x, y, direction = robot.pose
        question = (
            f"You drive a small robot. Your goal: {self.goal}. The photo is what you see.\n"
            f"Time: {robot.time:.0f} s. You are at x={x:.1f}, y={y:.1f}, facing {math.degrees(direction):.0f} degrees.\n"
            f"Free space ahead: {robot.front_m} m. The middle of the photo is {robot.depth[height // 2, width // 2]:.1f} m away.\n"
            f"Last result: {robot.nav['text']}. You drove through {len(robot.visited)} places "
            f"and photographed {len(robot.seen)} places.\n"
            f"Your memory: {self.memory[-6:]}\n"
            "If free space ahead is under 1 m, turn left or right. Use back only if you are stuck.\n"
            "Reply with ONE command only, no explanation:\n"
            "forward | back | left | right\n"
            "point X Y   (you see the goal: its place in the photo, X and Y from 0 to 100, from the top left)\n"
            "explore     (you do not see the goal: go to another room)\n"
            "done        (you are next to the goal)")
        answer, usage = self.ask_ai(question, robot.rgb)
        found = re.search(r"\b(forward|back|left|right|point|explore|done)\b", answer)
        command = found.group(1) if found else ""
        numbers = [min(int(n), 99) for n in re.findall(r"\d+", answer)]
        print(f"step {robot.step}, AI says: {answer}")
        self.remember(f"{robot.time:.0f}s: {command}")

        # 4. ACT
        if command == "forward" and robot.front_m < 0.8:               # never trust the AI blindly
            command = "left"
        if command == "point" and len(numbers) >= 2:                    # photo point -> map place
            return Action(pixel_to_map=[[numbers[0] * width / 100, numbers[1] * height / 100]], usage=usage)
        if command == "explore":
            return Action(go_to=self.random_place(), usage=usage)
        if command == "done":
            self.goal = ""
            return Action(finish={"xy": [x, y]}, usage=usage)
        if command == "forward":
            return Action(move=0.7, usage=usage)
        if command == "back":
            return Action(move=-0.4, usage=usage)
        if command == "left":
            return Action(turn=45, usage=usage)
        if command == "right":
            return Action(turn=-45, usage=usage)
        return Action(usage=usage)

    # ---------------- AT THE END ----------------
    def close(self):
        print(f"agent stopped, it remembers {len(self.memory)} things")
