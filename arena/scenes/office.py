"""
Built-in procedural office: a corridor with four rooms, doorways, furniture,
readable wall signs and textures.

Plan (meters, +X east, +Y north), building 20 x 12:

    y=6  +----------------------+----------------------+
         |  OFFICE 101          |  MEETING 102         |
         |                      |                      |
   y=1.25+-----[door]-----------+-----[door]-----------+
         |                 CORRIDOR A                  |
  y=-1.25+-----[door]---------------+----[door]--------+
         |  LAB 103                 |  KITCHEN 104     |
    y=-6 +--------------------------+------------------+
        x=-10                      x=1                x=10
"""
from __future__ import annotations

import math

from . import textures as tx
from .base import (Scene, SceneInfo, SceneObject, SpawnPoint, add_ground_plane, compound,
                   textured_box, textured_quad)
from ..world import World

T = 0.15      # wall thickness
H = 2.6       # wall height
DOOR_W = 1.3
DOOR_H = 2.1
SIGN_Z = 1.25

WOOD = [0.55, 0.38, 0.22, 1]
DARK = [0.18, 0.18, 0.2, 1]
METAL = [0.62, 0.64, 0.68, 1]
WHITE = [0.93, 0.93, 0.92, 1]


class OfficeScene(Scene):
    name = "office"

    def __init__(self, xmin=-10.0, xmax=10.0, ymin=-6.0, ymax=6.0, corridor_half=1.25):
        self.xmin, self.xmax, self.ymin, self.ymax = xmin, xmax, ymin, ymax
        self.ch = corridor_half

    # ------------------------------------------------------------ helpers
    def _tex(self, path):
        return path

    def _wall_x(self, y, x0, x1, doors=()):
        """Wall running along X at height y, with door gaps [(x_center, width)]."""
        cuts = sorted((xc - w / 2, xc + w / 2) for xc, w in doors)
        x = x0
        for a, b in cuts + [(x1, x1)]:
            if a - x > 0.01:
                textured_box(self.w, [(x + a) / 2, y, H / 2], [(a - x) / 2, T / 2, H / 2], self.t_wall)
            if b > a:   # lintel above the door
                textured_box(self.w, [(a + b) / 2, y, (DOOR_H + H) / 2], [(b - a) / 2, T / 2, (H - DOOR_H) / 2],
                             self.t_wall, v_range=(0.6, 1.0))
            x = b

    def _wall_y(self, x, y0, y1, doors=()):
        cuts = sorted((yc - w / 2, yc + w / 2) for yc, w in doors)
        y = y0
        for a, b in cuts + [(y1, y1)]:
            if a - y > 0.01:
                textured_box(self.w, [x, (y + a) / 2, H / 2], [T / 2, (a - y) / 2, H / 2], self.t_wall)
            if b > a:
                textured_box(self.w, [x, (a + b) / 2, (DOOR_H + H) / 2], [T / 2, (b - a) / 2, (H - DOOR_H) / 2],
                             self.t_wall, v_range=(0.6, 1.0))
            y = b

    def _floor(self, name, x0, y0, x1, y1, tex_path):
        tid = self._tex(tex_path)
        textured_quad(self.w, [(x0 + x1) / 2, (y0 + y1) / 2, 0.002], None, x1 - x0, y1 - y0, tid,
                      horizontal=True)

    def _sign(self, key, title, subtitle, pos, normal, w=0.8, h=0.4, bg=(24, 72, 140), arrow=None):
        path = tx.sign(f"sign_{key}", title, subtitle, bg=bg, arrow=arrow)
        textured_quad(self.w, pos, normal, w, h, self._tex(path))

    def _obj(self, name, kind, x, y, room, body, z=0.0):
        self.objects.append(SceneObject(name, kind, x, y, z, room, body))

    # ------------------------------------------------------------ furniture
    def desk(self, x, y, yaw=0.0, room=""):
        b = compound(self.w, [
            ("box", [0.7, 0.35, 0.02], [0, 0, 0.74], WOOD),
            ("box", [0.025, 0.025, 0.36], [0.65, 0.3, 0.36], METAL),
            ("box", [0.025, 0.025, 0.36], [-0.65, 0.3, 0.36], METAL),
            ("box", [0.025, 0.025, 0.36], [0.65, -0.3, 0.36], METAL),
            ("box", [0.025, 0.025, 0.36], [-0.65, -0.3, 0.36], METAL),
            ("box", [0.65, 0.01, 0.25], [0, 0.32, 0.45], WOOD),                  # modesty panel
            ("box", [0.25, 0.02, 0.16], [0, 0.15, 0.98], DARK),                  # monitor
            ("box", [0.03, 0.03, 0.06], [0, 0.17, 0.80], DARK),
        ], [x, y], yaw)
        self._obj(f"desk_{len(self.objects)}", "desk", x, y, room, b, 0.75)

    def chair(self, x, y, yaw=0.0, color=(0.15, 0.3, 0.6, 1), room=""):
        c = list(color)
        b = compound(self.w, [
            ("box", [0.22, 0.22, 0.04], [0, 0, 0.46], c),
            ("box", [0.22, 0.03, 0.25], [0, 0.21, 0.75], c),
            ("cyl", [0.05, 0.42], [0, 0, 0.23], METAL),   # thick post: robots bump into it
            ("box", [0.25, 0.03, 0.02], [0, 0, 0.03], DARK, False),
            ("box", [0.03, 0.25, 0.02], [0, 0, 0.03], DARK, False),
        ], [x, y], yaw)
        self._obj(f"chair_{len(self.objects)}", "chair", x, y, room, b, 0.46)

    def cabinet(self, x, y, yaw=0.0, w=0.9, d=0.45, h=1.8, color=(0.7, 0.72, 0.75, 1), room="", name="cabinet"):
        c = list(color)
        parts = [("box", [w / 2, d / 2, h / 2], [0, 0, h / 2], c)]
        for k in range(1, 4):   # drawer / door lines
            parts.append(("box", [w / 2 - 0.03, 0.005, 0.01], [0, -d / 2 - 0.005, h * k / 4], DARK, False))
        b = compound(self.w, parts, [x, y], yaw)
        self._obj(f"{name}_{len(self.objects)}", name, x, y, room, b)

    def bookshelf(self, x, y, yaw=0.0, room=""):
        parts = [("box", [0.45, 0.17, 0.9], [0, 0.0, 0.9], WOOD)]
        colors = [[0.7, 0.1, 0.1, 1], [0.1, 0.4, 0.7, 1], [0.9, 0.7, 0.1, 1], [0.2, 0.6, 0.3, 1]]
        for k in range(4):
            for i in range(5):
                parts.append(("box", [0.04, 0.1, 0.12], [-0.34 + i * 0.17, -0.1, 0.3 + k * 0.42],
                              colors[(i + k) % 4], False))
        b = compound(self.w, parts, [x, y], yaw)
        self._obj(f"bookshelf_{len(self.objects)}", "bookshelf", x, y, room, b)

    def plant(self, x, y, room=""):
        b = compound(self.w, [
            ("cyl", [0.18, 0.4], [0, 0, 0.2], [0.75, 0.42, 0.25, 1]),
            ("sphere", 0.32, [0, 0, 0.7], [0.18, 0.55, 0.22, 1]),
            ("sphere", 0.22, [0.1, 0.05, 1.0], [0.22, 0.62, 0.25, 1]),
        ], [x, y])
        self._obj(f"plant_{len(self.objects)}", "plant", x, y, room, b)

    def sofa(self, x, y, yaw=0.0, color=(0.55, 0.12, 0.12, 1), room=""):
        c = list(color)
        b = compound(self.w, [
            ("box", [0.9, 0.4, 0.22], [0, 0, 0.22], c),
            ("box", [0.9, 0.1, 0.25], [0, 0.32, 0.65], c),
            ("box", [0.1, 0.4, 0.15], [0.85, 0, 0.55], c),
            ("box", [0.1, 0.4, 0.15], [-0.85, 0, 0.55], c),
        ], [x, y], yaw)
        self._obj(f"sofa_{len(self.objects)}", "sofa", x, y, room, b)

    def table(self, x, y, w=1.2, d=0.8, yaw=0.0, top=WHITE, room="", name="table"):
        b = compound(self.w, [
            ("box", [w / 2, d / 2, 0.02], [0, 0, 0.74], list(top)),
            ("cyl", [0.05, 0.72], [w / 2 - 0.25, 0, 0.36], METAL),
            ("cyl", [0.05, 0.72], [-(w / 2 - 0.25), 0, 0.36], METAL),
            ("box", [0.3, 0.25, 0.02], [w / 2 - 0.25, 0, 0.02], DARK, False),
            ("box", [0.3, 0.25, 0.02], [-(w / 2 - 0.25), 0, 0.02], DARK, False),
        ], [x, y], yaw)
        self._obj(f"{name}_{len(self.objects)}", name, x, y, room, b, 0.75)

    def lab_bench(self, x, y, yaw=0.0, room=""):
        b = compound(self.w, [
            ("box", [0.9, 0.35, 0.45], [0, 0, 0.45], [0.85, 0.86, 0.88, 1]),
            ("box", [0.92, 0.37, 0.02], [0, 0, 0.91], DARK),
            ("box", [0.15, 0.12, 0.12], [-0.5, 0, 1.05], [0.2, 0.5, 0.8, 1]),     # equipment
            ("cyl", [0.05, 0.25], [0.0, 0.05, 1.05], [0.9, 0.5, 0.1, 1]),
            ("box", [0.2, 0.15, 0.08], [0.5, 0, 1.01], [0.3, 0.3, 0.32, 1]),
        ], [x, y], yaw)
        self._obj(f"lab_bench_{len(self.objects)}", "lab_bench", x, y, room, b, 0.92)

    def counter(self, x, y, length, yaw=0.0, room=""):
        b = compound(self.w, [
            ("box", [length / 2, 0.3, 0.44], [0, 0, 0.44], [0.9, 0.9, 0.88, 1]),
            ("box", [length / 2 + 0.02, 0.32, 0.02], [0, 0, 0.9], [0.3, 0.28, 0.27, 1]),
            ("box", [0.25, 0.2, 0.01], [length / 4, 0, 0.92], METAL, False),         # sink
        ], [x, y], yaw)
        self._obj(f"counter_{len(self.objects)}", "counter", x, y, room, b, 0.9)

    def fridge(self, x, y, yaw=0.0, room=""):
        b = compound(self.w, [
            ("box", [0.35, 0.33, 0.9], [0, 0, 0.9], [0.92, 0.93, 0.95, 1]),
            ("box", [0.01, 0.01, 0.25], [0.25, -0.34, 1.1], METAL, False),
        ], [x, y], yaw)
        self._obj("fridge", "fridge", x, y, room, b)

    def bin(self, x, y, room="", color=(0.2, 0.45, 0.25, 1)):
        b = compound(self.w, [("cyl", [0.17, 0.5], [0, 0, 0.25], list(color))], [x, y])
        self._obj(f"bin_{len(self.objects)}", "bin", x, y, room, b)

    def ball(self, x, y, color=(0.9, 0.15, 0.1, 1), room="", name="red_ball"):
        """A small target object (e.g. for 'find the red ball' tasks)."""
        b = compound(self.w, [("sphere", 0.12, [0, 0, 0.12], list(color))], [x, y])
        self._obj(name, "ball", x, y, room, b, 0.12)

    # ------------------------------------------------------------ build
    def build(self, world: World) -> SceneInfo:
        self.w = world
        self.objects = []
        X0, X1, Y0, Y1, C = self.xmin, self.xmax, self.ymin, self.ymax, self.ch
        S = 1.0   # x of the south divider

        add_ground_plane(world)
        self.t_wall = self._tex(tx.wall())

        rooms = {
            "office_101": (X0, C, 0.0, Y1),
            "meeting_102": (0.0, C, X1, Y1),
            "lab_103": (X0, Y0, S, -C),
            "kitchen_104": (S, Y0, X1, -C),
            "corridor": (X0, -C, X1, C),
        }

        # floors
        self._floor("corridor", X0, -C, X1, C, tx.floor_tiles("floor_corridor", (X1 - X0, 2 * C)))
        self._floor("office", X0, C, 0, Y1, tx.carpet("floor_office", (0 - X0, Y1 - C)))
        self._floor("meeting", 0, C, X1, Y1, tx.wood_floor("floor_meeting", (X1, Y1 - C)))
        self._floor("lab", X0, Y0, S, -C, tx.floor_tiles("floor_lab", (S - X0, -C - Y0), tile_m=0.4,
                                                         a=(222, 228, 230), b=(208, 216, 220)))
        self._floor("kitchen", S, Y0, X1, -C, tx.floor_tiles("floor_kitchen", (X1 - S, -C - Y0), tile_m=0.5,
                                                             a=(200, 70, 60), b=(235, 230, 220)))

        # walls: outer shell (west wall has the emergency exit, blocked by glass later if needed)
        self._wall_x(Y1, X0 - T / 2, X1 + T / 2)
        self._wall_x(Y0, X0 - T / 2, X1 + T / 2)
        self._wall_y(X0, Y0, Y1)
        self._wall_y(X1, Y0, Y1)
        # corridor walls with doors
        self._wall_x(C, X0, X1, doors=[(-3.0, DOOR_W), (3.0, DOOR_W)])
        self._wall_x(-C, X0, X1, doors=[(-3.0, DOOR_W), (4.0, DOOR_W)])
        # room dividers
        self._wall_y(0.0, C, Y1)
        self._wall_y(S, Y0, -C)

        # -------- signs (corridor side, next to every door)
        n_face = C - T / 2 - 0.01
        self._sign("101", "101", "OFFICE", [-1.9, n_face, SIGN_Z], (0, -1))
        self._sign("102", "102", "MEETING ROOM", [4.1, n_face, SIGN_Z], (0, -1), bg=(20, 110, 70))
        s_face = -C + T / 2 + 0.01
        self._sign("103", "103", "LABORATORY", [-4.1, s_face, SIGN_Z], (0, 1), bg=(150, 40, 40))
        self._sign("104", "104", "KITCHEN", [5.1, s_face, SIGN_Z], (0, 1), bg=(200, 120, 20))
        # corridor ends
        self._sign("corr_w", "EXIT", "EMERGENCY EXIT", [X0 + T / 2 + 0.01, 0, 1.5], (1, 0),
                   w=1.0, h=0.5, bg=(20, 130, 60))
        self._sign("corr_e", "CORRIDOR A", "ROOMS 101 - 104", [X1 - T / 2 - 0.01, 0, 1.5], (-1, 0),
                   w=1.2, h=0.5, bg=(60, 60, 70))
        # inside rooms (big name plate on the far wall)
        self._sign("in101", "OFFICE 101", "OPEN SPACE", [-5.0, Y1 - T / 2 - 0.01, 1.5], (0, -1), w=1.4, h=0.6)
        self._sign("in102", "MEETING 102", "PLEASE KEEP QUIET", [9.9 - T / 2 - 0.01 - 0.0, 2.6, 1.5],
                   (-1, 0), w=1.4, h=0.6, bg=(20, 110, 70))
        self._sign("in103", "LAB 103", "AUTHORIZED STAFF", [-6.5, Y0 + T / 2 + 0.01, 1.5], (0, 1),
                   w=1.4, h=0.6, bg=(150, 40, 40))
        self._sign("in104", "KITCHEN 104", "CLEAN UP AFTER YOURSELF", [X1 - T / 2 - 0.01, -4.0, 1.5],
                   (-1, 0), w=1.4, h=0.6, bg=(200, 120, 20))
        # whiteboard in the meeting room
        wb = tx.whiteboard("whiteboard_102", ["ROBOT ARENA", "1. find the red ball", "2. meet in 104",
                                              "3. avoid humans"])
        textured_quad(world, [5.5, Y1 - T / 2 - 0.01, 1.4], (0, -1), 2.0, 1.1, self._tex(wb))

        # -------- furniture
        # Office 101: desks along the north wall, cabinet, bookshelf, plant
        for xd in (-8.3, -6.2, -2.0):
            self.desk(xd, 5.35, math.pi, room="office_101")
            self.chair(xd, 4.6, math.pi, room="office_101")
        self.cabinet(-9.6, 2.3, -math.pi / 2, room="office_101")
        self.bookshelf(-9.72, 4.0, -math.pi / 2, room="office_101")
        self.plant(-0.45, 5.5, room="office_101")
        self.bin(-0.4, 1.8, room="office_101")

        # Meeting 102: big table with chairs, sofa, plant
        self.table(6.0, 3.6, w=3.2, d=1.2, top=WOOD, room="meeting_102", name="meeting_table")
        for xc in (5.0, 6.0, 7.0):
            self.chair(xc, 4.55, math.pi, color=(0.1, 0.1, 0.12, 1), room="meeting_102")
            self.chair(xc, 2.65, 0.0, color=(0.1, 0.1, 0.12, 1), room="meeting_102")
        self.sofa(1.4, 5.35, math.pi, room="meeting_102")
        self.plant(9.5, 5.5, room="meeting_102")
        self.plant(0.5, 1.8, room="meeting_102")

        # Lab 103: benches along the south wall, shelves, cabinets
        for xb in (-8.5, -4.0, -1.5):
            self.lab_bench(xb, -5.5, room="lab_103")
        self.cabinet(-9.7, -3.0, math.pi / 2, w=1.2, d=0.5, h=2.0, color=(0.85, 0.85, 0.82, 1),
                     room="lab_103", name="lab_cabinet")
        self.table(-4.5, -3.3, w=1.4, d=0.7, room="lab_103", name="lab_table")
        self.chair(-4.5, -2.6, 0.0, color=(0.6, 0.6, 0.62, 1), room="lab_103")
        self.ball(0.3, -5.4, room="lab_103")        # target object

        # Kitchen 104: counter, fridge, table, chairs, bins
        self.counter(7.5, -5.6, 4.6, room="kitchen_104")
        self.fridge(9.5, -2.0, -math.pi / 2, room="kitchen_104")
        self.table(6.5, -3.4, w=1.2, d=0.8, room="kitchen_104", name="kitchen_table")
        self.chair(6.0, -2.7, math.pi, color=(0.85, 0.5, 0.1, 1), room="kitchen_104")
        self.chair(7.0, -4.1, 0.0, color=(0.85, 0.5, 0.1, 1), room="kitchen_104")
        self.bin(1.5, -5.6, room="kitchen_104", color=(0.2, 0.3, 0.7, 1))
        self.bin(1.9, -5.6, room="kitchen_104", color=(0.85, 0.75, 0.1, 1))

        # Corridor: plants and a bench at the ends
        self.plant(-9.5, 0.8, room="corridor")
        self.plant(9.5, -0.8, room="corridor")
        self.sofa(8.0, 0.85, math.pi, color=(0.2, 0.35, 0.5, 1), room="corridor")

        spawn = {
            "office_101": SpawnPoint(-5.0, 3.0, 0.0),
            "meeting_102": SpawnPoint(2.2, 3.4, -math.pi / 2),
            "lab_103": SpawnPoint(-6.5, -3.2, math.pi / 2),
            "kitchen_104": SpawnPoint(3.5, -3.8, 0.0),
            "corridor_w": SpawnPoint(-7.0, 0.0, 0.0),
            "corridor_e": SpawnPoint(6.0, 0.0, math.pi),
        }
        return SceneInfo(name="office", spawn_points=spawn, bounds=(X0, Y0, X1, Y1),
                         objects=self.objects, rooms=rooms,
                         overview_camera=(15.0, 0.0, -65.0, (0.0, -0.5, 0.0)))
