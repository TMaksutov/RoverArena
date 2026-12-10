"""The map as the human sees it on the web page, as a picture for the agent, and the way back from a
click on that picture to metres."""
import math
import os

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from arena.mapdata import load_map


class MapView:
    def __init__(self, map_dir: str, size: int = 2200):
        img, meta, _ = load_map(map_dir)
        self.res, (self.x0, self.y0) = meta["resolution"], meta["origin"][:2]
        self.rows, cols = img.shape
        self.scale = max(1, size // max(self.rows, cols))               # picture pixels per map pixel
        base = Image.fromarray(np.asarray(img))   # white floor, black walls, like the web page
        self.base = base.resize((cols * self.scale, self.rows * self.scale), Image.NEAREST).convert("RGB")
        w, h = self.base.size
        for corner in ((0, 0), (w - 1, 0), (0, h - 1), (w - 1, h - 1)):     # outside the building: grey, not floor
            if self.base.getpixel(corner) == (254, 254, 254):
                ImageDraw.floodfill(self.base, corner, (190, 190, 190))
        self._grid()

    def _grid(self):
        """Thin lines with their x and y in metres, like on the web page."""
        pen, font = ImageDraw.Draw(self.base), ImageFont.load_default(28)
        wide, high = self.base.size
        (x1, y1), step = self.world(wide, 0), 2
        if max(x1 - self.x0, y1 - self.y0) <= 20:
            step = 1
        for x in range(math.ceil(self.x0 / step) * step, int(x1) + 1, step):
            u = self.pixel(x, self.y0)[0]
            pen.line([(u, 0), (u, high)], fill=(160, 160, 160), width=2)
            pen.text((u + 4, high - 32), str(x), fill=(0, 90, 200), font=font)
        for y in range(math.ceil(self.y0 / step) * step, int(y1) + 1, step):
            v = self.pixel(self.x0, y)[1]
            pen.line([(0, v), (wide, v)], fill=(160, 160, 160), width=2)
            pen.text((4, v - 32), str(y), fill=(0, 90, 200), font=font)

    def pixel(self, x: float, y: float):
        return ((x - self.x0) / self.res * self.scale, (self.rows - (y - self.y0) / self.res) * self.scale)

    def world(self, u: float, v: float):
        return [round(self.x0 + u / self.scale * self.res, 2), round(self.y0 + (self.rows - v / self.scale) * self.res, 2)]

    def draw(self, pose, path, lidar=(), unreachable=()) -> np.ndarray:
        picture = self.base.copy()
        pen = ImageDraw.Draw(picture)
        if len(path) > 1:                                               # green: where it is driving
            pen.line([self.pixel(*p) for p in path], fill=(0, 170, 0), width=6)
        for p in lidar:                                                 # blue: movable things the lidar sees
            u, v = self.pixel(*p)
            pen.rectangle([u - 4, v - 4, u + 4, v + 4], fill=(50, 150, 255))
        for p in unreachable:                                           # red dots: could not drive there
            u, v = self.pixel(*p)
            pen.ellipse([u - 12, v - 12, u + 12, v + 12], fill=(230, 0, 0))
        (u, v), a = self.pixel(pose[0], pose[1]), pose[2]               # red arrow: the robot
        tip = [(u + r * math.cos(a + t), v - r * math.sin(a + t)) for r, t in ((24, 0), (18, 2.4), (18, -2.4))]
        pen.polygon(tip, fill=(255, 80, 80), outline=(0, 0, 0))
        return np.asarray(picture)


def open_map(map_dir):
    return MapView(map_dir) if map_dir and os.path.isdir(map_dir) else None
