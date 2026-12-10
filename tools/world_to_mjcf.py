"""
Convert a RoverArena map (maps/*.json or assets/scans/*/map.json) into a MuJoCo scene package.

    python tools/world_to_mjcf.py maps/office_training.json  build/scenes/office
    python tools/world_to_mjcf.py assets/scans/replica_apartment_1/map.json  build/scenes/replica_apartment_1

Output folder:
    scene.xml    MJCF: textured visual geoms (group 1) + invisible collision boxes (group 3), floor
    scene.json   {name, bounds, flat, spawn_points, objects, rooms, floor_cut}
    map/         map.pgm, map.yaml, map_points.npy/.csv (what the brains get at the start)
    meshes/, textures/

Movable objects collide with the boxes of footprint_boxes().
The collision boxes of the house come from the 2 cm obstacle grid (everything solid between the floor and 20 cm),
merged into rectangles, because MuJoCo collides meshes as convex hulls only.
This tool uses the old scene builders (arena/scenes) once, offline; the sim only reads the package.
"""
import json
import math
import os
import shutil
import sys
from dataclasses import asdict
from types import SimpleNamespace

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from arena.mapdata import RawMap                      # noqa: E402
from arena.scenes import make_scene                   # noqa: E402
from arena.world import BASE_Z, CAM_Z, World, robot_shapes  # noqa: E402

COLLIDE_RES, COLLIDE_TOP = 0.02, 0.20


def wxyz(q):
    return f"{q[3]:.6f} {q[0]:.6f} {q[1]:.6f} {q[2]:.6f}"


def f(v):
    return " ".join(f"{float(x):.5g}" for x in v)


def write_obj(path, V, F, UV=None, N=None):
    N = None                      # MuJoCo computes normals; mismatched counts broke compiling
    if UV is not None and len(UV) != len(V):
        UV = None
    with open(path, "w") as o:
        for v in V:
            o.write("v %.5f %.5f %.5f\n" % tuple(v))
        if UV is not None:
            for t in UV:
                o.write("vt %.5f %.5f\n" % tuple(t))
        if N is not None:
            for n in N:
                o.write("vn %.4f %.4f %.4f\n" % tuple(n))
        for a, b, c in F + 1:
            if UV is not None and N is not None:
                o.write(f"f {a}/{a}/{a} {b}/{b}/{b} {c}/{c}/{c}\n")
            elif UV is not None:
                o.write(f"f {a}/{a} {b}/{b} {c}/{c}\n")
            else:
                o.write(f"f {a} {b} {c}\n")


class Pkg:
    def __init__(self, out, flat):
        self.out, self.flat = out, flat
        for d in ("meshes", "textures"):
            os.makedirs(os.path.join(out, d), exist_ok=True)
        self.assets, self.mats, self.tex_ids, self.n = [], {}, {}, 0

    def material(self, key, rgba, tex_png=None):
        """Material name for a colour or a texture (png path); deduplicated."""
        k = tex_png or tuple(round(c, 3) for c in rgba)     # by looks: the 3D view allows at most 999 materials
        if k in self.mats:
            return self.mats[k]
        name = f"m{len(self.mats)}"
        emis = (' emission="0.25"' if self.flat else "") + ' specular="0.35" shininess="0.5"'
        if tex_png:
            if tex_png not in self.tex_ids:
                tn = f"t{len(self.tex_ids)}"
                dst = f"textures/{tn}.png"
                shutil.copyfile(tex_png, os.path.join(self.out, dst))
                self.tex_ids[tex_png] = tn
                self.assets.append(f'<texture name="{tn}" type="2d" file="{dst}"/>')
            self.assets.append(f'<material name="{name}" texture="{self.tex_ids[tex_png]}" rgba="1 1 1 1"{emis}/>')
        else:
            self.assets.append(f'<material name="{name}" rgba="{f(rgba)}"{emis}/>')
        self.mats[k] = name
        return name

    def mesh(self, V, F, UV=None, N=None):
        name = f"mesh{self.n}"
        self.n += 1
        write_obj(os.path.join(self.out, "meshes", name + ".obj"), V, F, UV, N)
        self.assets.append(f'<mesh name="{name}" file="meshes/{name}.obj" inertia="shell"/>')
        return name


def local_path(url):
    return os.path.join(ROOT, url.lstrip("/").removeprefix("files/").replace("/", os.sep))


def visual_geoms(pkg, shapes):
    out = []
    for s in shapes:
        g = s["g"]
        rgba = s.get("rgba") or [0.8, 0.8, 0.8, 1]
        pos = f(s.get("pos", (0, 0, 0)))
        quat = wxyz(s.get("orn", (0, 0, 0, 1)))
        common = 'contype="0" conaffinity="0" group="1"'
        if g == "box":
            sz = " ".join(f"{v / 2:.5g}" for v in s["size"])
            out.append(f'<geom type="box" size="{sz}" pos="{pos}" quat="{quat}" material="{pkg.material("c", rgba)}" {common}/>')
        elif g == "cyl":
            out.append(f'<geom type="cylinder" size="{s["r"]:.5g} {s["l"] / 2:.5g}" pos="{pos}" quat="{quat}" '
                       f'material="{pkg.material("c", rgba)}" {common}/>')
        elif g == "sphere":
            r = s.get("r", s.get("radius", 0.1))
            out.append(f'<geom type="sphere" size="{r:.5g}" pos="{pos}" quat="{quat}" material="{pkg.material("c", rgba)}" {common}/>')
        elif g == "mesh":
            V = np.asarray(s["v"], float).reshape(-1, 3)
            F = np.asarray(s["i"], np.int64).reshape(-1, 3)
            UV = np.asarray(s["uv"], float).reshape(-1, 2) if s.get("uv") else None
            N = np.asarray(s["n"], float).reshape(-1, 3) if s.get("n") else None
            tex = local_path(s["tex"]) if s.get("tex") else None
            if len(V) < 4 or len(F) < 1:
                continue
            mn = pkg.mesh(V, F, UV if tex else None, N)
            out.append(f'<geom type="mesh" mesh="{mn}" pos="{pos}" quat="{quat}" '
                       f'material="{pkg.material(("t", tex), rgba, tex)}" {common}/>')
        elif g == "file":
            out += file_geoms(pkg, local_path(s["url"]), s.get("scale", [1, 1, 1]), pos, quat, common, s.get("drop") or (),
                              s.get("orn", (0, 0, 0, 1)), s.get("pos", (0, 0, 0)))
    return out


def file_geoms(pkg, path, scale, pos, quat, common, drop=(), orn=(0, 0, 0, 1), opos=(0, 0, 0)):
    import trimesh
    sc = trimesh.load(path, force="scene")
    R = trimesh.transformations.quaternion_matrix([orn[3], orn[0], orn[1], orn[2]])[:3, :3]
    out = []
    for geom in sc.dump():
        if not hasattr(geom, "faces") or len(geom.faces) == 0 or geom.metadata.get("name") in drop:
            continue
        V = np.asarray(geom.vertices, float) * np.asarray(scale, float)
        W = V @ R.T
        z = W[:, 2] + opos[2]
        ext = W.max(0) - W.min(0)
        if z.max() < 0.015 and ext[0] * ext[1] < 15.0:      # a rug or mat lying on the floor: lift it 5 mm, or
            V = (W + [0, 0, 0.005]) @ R                     # it flickers against the floor (same height, z-fighting)
        F = np.asarray(geom.faces, np.int64)
        vis, tex_png, rgba, UV = geom.visual, None, [0.8, 0.8, 0.8, 1], None
        mat = getattr(vis, "material", None)
        img = getattr(mat, "baseColorTexture", None) or getattr(mat, "image", None)
        if img is not None and getattr(vis, "uv", None) is not None:
            tex_png = os.path.join(pkg.out, "textures", f"src{pkg.n}.png")
            img.convert("RGB").save(tex_png)
            UV = np.asarray(vis.uv, float)
        else:
            bc = getattr(mat, "baseColorFactor", None)
            if bc is not None:
                rgba = [c / 255.0 for c in bc] if max(bc) > 1 else list(bc)
        N = np.asarray(geom.vertex_normals, float)
        if len(V) < 4 or len(F) < 1:
            continue
        mn = pkg.mesh(V, F, UV, N)
        out.append(f'<geom type="mesh" mesh="{mn}" pos="{pos}" quat="{quat}" '
                   f'material="{pkg.material(("f", pkg.n), rgba, tex_png)}" {common}/>')
    return out


ROVER_COLOR = [0.95, 0.6, 0.1, 1]
CAM_PITCH = 5.0       # degrees up
CAM_FOVY = 60.0


def rover_xml(pkg):
    """The standard rover: planar joints (x, y, yaw) driven by velocity actuators, a box that collides with
    the scene, the real visuals, and the front camera. The sim sets qpos = [x, y, yaw] to place it."""
    shapes = robot_shapes(ROVER_COLOR)
    fix = lambda t: t.replace('group="1"', 'group="2"')
    wheels = {}                                  # (x, y) of the axle -> its shapes (they spin about y)
    body = []
    for sh in shapes:
        if sh.get("wheel"):
            wheels.setdefault((sh["wheel"][0], sh["wheel"][1]), []).append(sh)
        else:
            body.append(sh)
    nl = chr(10)
    geoms = fix((nl + "        ").join(visual_geoms(pkg, body)))
    for i, ((wx, wy), shs) in enumerate(wheels.items()):
        moved = [dict(sh, pos=[sh["pos"][0] - wx, sh["pos"][1] - wy, sh["pos"][2]]) for sh in shs]
        g = fix((nl + "          ").join(visual_geoms(pkg, moved)))
        geoms += (nl + f'      <body name="wheel{i}" pos="{wx:.5f} {wy:.5f} 0"><inertial pos="0 0 0" mass="0.01" diaginertia="1e-5 1e-5 1e-5"/>'
                  f'<joint name="wheel{i}" type="hinge" axis="0 1 0"/>' + nl + f'          {g}</body>')
    p = math.radians(CAM_PITCH)
    return f"""<body name="rover" pos="0 0 {BASE_Z}">
      <joint name="rover_x" type="slide" axis="1 0 0" damping="0"/>
      <joint name="rover_y" type="slide" axis="0 1 0" damping="0"/>
      <joint name="rover_yaw" type="hinge" axis="0 0 1" damping="0" armature="0.1"/>
      <inertial pos="0 0 0" mass="1.5" diaginertia="0.01 0.01 0.02"/>
      <geom name="rover_col" type="box" size="0.097 0.084 0.06" pos="0 0 0.045" group="3" rgba="0 0 1 0.2"/>
      <body name="chassis">
      <!-- look-only wobble: on a child body without collision, so contacts can never push these joints -->
      <joint name="shake_z" type="slide" axis="0 0 1" damping="0"/>
      <joint name="shake_roll" type="hinge" axis="1 0 0" damping="0"/>
      <joint name="shake_pitch" type="hinge" axis="0 1 0" damping="0"/>
      <inertial pos="0 0 0" mass="0.01" diaginertia="1e-5 1e-5 1e-5"/>
      <camera name="front" pos="0.024 0 {CAM_Z}" xyaxes="0 -1 0 {-math.sin(p):.5f} 0 {math.cos(p):.5f}" fovy="{CAM_FOVY}"/>
      {geoms}
      </body>
    </body>"""


def collision_boxes(grid):
    """Merge solid grid cells into rectangles: runs along x, then stack equal runs along y."""
    occ = grid.occ
    h, w = occ.shape
    runs = {}
    for j in range(h):
        row = occ[j]
        i = 0
        while i < w:
            if row[i]:
                k = i
                while k < w and row[k]:
                    k += 1
                runs.setdefault((i, k), []).append(j)
                i = k
            else:
                i += 1
    rects = []
    for (i0, i1), js in runs.items():
        js.sort()
        a = prev = js[0]
        for j in js[1:] + [None]:
            if j is None or j != prev + 1:
                rects.append((i0, i1, a, prev + 1))
                a = j
            prev = j if j is not None else prev
    res, (ox, oy) = grid.res, grid.origin
    return [((ox + (i0 + i1) / 2 * res), (oy + (j0 + j1) / 2 * res), (i1 - i0) * res / 2, (j1 - j0) * res / 2)
            for i0, i1, j0, j1 in rects]


VOID_RES = 0.1


def outside_mask(xml_path, box):
    """Cells (0.1 m) with no floor or anything below z=3 m, connected to the border: the outside of a scanned house."""
    import mujoco
    from scipy import ndimage
    m = mujoco.MjModel.from_xml_path(xml_path)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    x0, y0, x1, y1 = box
    nx, ny = int(math.ceil((x1 - x0) / VOID_RES)), int(math.ceil((y1 - y0) / VOID_RES))
    mask = np.array([0, 1, 0, 0, 0, 0], np.uint8)
    gid = np.zeros(1, np.int32)
    down = np.array([0.0, 0.0, -1.0])
    empty = np.zeros((ny, nx), bool)
    for j in range(ny):
        for i in range(nx):
            o = np.array([x0 + (i + 0.5) * VOID_RES, y0 + (j + 0.5) * VOID_RES, 3.0])
            empty[j, i] = mujoco.mj_ray(m, d, o, down, mask, 1, -1, gid) < 0
    lab, _ = ndimage.label(empty)
    edge = set(lab[0].tolist()) | set(lab[-1].tolist()) | set(lab[:, 0].tolist()) | set(lab[:, -1].tolist())
    edge.discard(0)
    out = np.isin(lab, list(edge))
    out &= ndimage.binary_dilation(~out, iterations=3)      # a 0.3 m wall along the house edge is enough
    return out, (x0, y0)


def block(g, void):
    """Mark the cells of g (a grid or RawMap with occ, res, origin) that lie on outside cells as obstacles."""
    out, (x0, y0) = void
    h, w = g.occ.shape
    ox, oy = g.origin[0], g.origin[1]
    xs = ox + (np.arange(w) + 0.5) * g.res
    ys = oy + (np.arange(h) + 0.5) * g.res
    ii = np.clip(((xs - x0) / VOID_RES).astype(int), 0, out.shape[1] - 1)
    jj = np.clip(((ys - y0) / VOID_RES).astype(int), 0, out.shape[0] - 1)
    cell = out[np.ix_(jj, ii)]
    cell &= ((xs[None, :] >= x0) & (ys[:, None] >= y0))
    g.occ |= cell
    if hasattr(g, "known"):
        g.known |= cell


def room_lamps(xml_path, rm):
    """Glowing ceiling lamps, one in the middle of every room (big rooms get more), and the lights of the scene.
    Rooms = free space split at doors (cells over 0.45 m from any wall)."""
    import mujoco
    from scipy import ndimage
    m = mujoco.MjModel.from_xml_path(xml_path)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    free = rm.known.astype(bool) & ~rm.occ.astype(bool)
    dist = ndimage.distance_transform_edt(free) * rm.res
    lab, n = ndimage.label(dist > 0.45)
    rng = np.random.default_rng(0)
    spots = []
    for k in range(1, n + 1):
        cells = np.argwhere(lab == k)
        area = len(cells) * rm.res ** 2
        if area < 1.0:
            continue
        nl = max(1, int(round(area / 14.0)))
        if nl == 1:
            spots.append(cells[np.argmax(dist[tuple(cells.T)])])
            continue
        c = cells[rng.choice(len(cells), nl, replace=False)].astype(float)       # k-means on the room's cells
        for _ in range(15):
            own = np.argmin(((cells[:, None, :] - c[None]) ** 2).sum(-1), axis=1)
            c = np.array([cells[own == i].mean(0) if (own == i).any() else c[i] for i in range(nl)])
        for ci in c:
            spots.append(cells[np.argmin(((cells - ci) ** 2).sum(-1))])
    mask = np.array([0, 1, 0, 0, 0, 0], np.uint8)
    gid = np.zeros(1, np.int32)
    out = []
    for i, (j, ii) in enumerate(spots):
        x, y = rm.origin[0] + (ii + 0.5) * rm.res, rm.origin[1] + (j + 0.5) * rm.res
        h = mujoco.mj_ray(m, d, np.array([x, y, 0.5]), np.array([0.0, 0.0, 1.0]), mask, 1, -1, gid)
        top = 0.5 + h if 0 <= h < 3.5 else 2.6
        out.append(f'<geom type="cylinder" size="0.16 0.015" pos="{x:.2f} {y:.2f} {top - 0.03:.2f}" material="lampshade" '
                   f'contype="0" conaffinity="0" group="1"/>')
    print(f"{len(spots)} ceiling lamps")
    # The light itself does not come from the lamps (OpenGL draws only 8 of them, so they would have to switch
    # while driving): four fixed lights from four sides, the same in every room.
    for dx, dy in ((0.7, 0.3), (-0.5, 0.6), (-0.6, -0.4), (0.4, -0.7)):
        out.append(f'<light directional="true" dir="{dx} {dy} -0.9" diffuse="0.23 0.22 0.2" specular="0.03 0.03 0.03" '
                   f'castshadow="false"/>')
    return "    " + (chr(10) + "    ").join(out) + chr(10)


# Real household things (Poly Haven, CC0, assets/objects/<id>/<id>.gltf). Masses are real ones; the floor resists
# each with Coulomb friction mu*m*g (joint frictionloss, gravity is off in the sim), so the rover (drive force 14 N)
# shoves a duck or a ball easily, a chair slowly and cannot move a full crate or toolbox.
#        id                          parts kept     scale  kg    shape   room (scene rooms; "a|b" = a, else b)
OBJECTS = [("cardboard_box_01",          "",            1.0, 0.8,  "hull", "hallway"        ),
           ("wooden_crate_01",           "",            1.0, 6.0,  "hull", "kitchen"        ),
           ("plastic_crate_01",          "",            1.0, 1.0,  "hull", "hallway"        ),
           ("plastic_monobloc_chair_01", "",            1.0, 2.5,  "hull", "dining_room"    ),
           ("painted_wooden_chair_01",   "",            1.0, 4.0,  "hull", "dining_room|living_room|bedroom_4"),
           ("wooden_stool_01",           "",            1.0, 2.0,  "hull", "kitchen"        ),
           ("folding_wooden_stool",      "",            1.0, 2.0,  "hull", "bathroom"       ),
           ("football",                  "football_inflated", 1.0, 0.43, "ball", "kids_room"      ),
           ("baseball_01",               "",            1.0, 0.15, "ball", "kids_room"      ),
           ("rubber_duck_toy",           "",            0.4, 0.1,  "hull", "kids_room"      ),
           ("carved_wooden_elephant",    "",            1.0, 0.3,  "hull", "living_room"    ),
           ("wicker_basket_01",          "",            1.0, 0.6,  "hull", "master_bedroom" ),
           ("planter_pot_clay",          "",            1.0, 2.5,  "hull", "living_room"    ),
           ("potted_plant_01",           "",            1.0, 5.0,  "hull", "hallway"        ),
           ("vintage_suitcase",          "vintage_suitcase_01", 1.0, 3.0, "hull", "guest_bedroom|bedroom_4|bedroom_2|hallway"),
           ("metal_toolbox",             "",            1.0, 5.0,  "hull", "hallway"        ),
           ("throw_pillows_01",          "throw_pillows_01_pillow01", 1.0, 0.4, "hull", "master_bedroom|bedroom_3|bedroom_2|guest_bedroom")]
FLOOR_MU = 0.4


def object_parts(pkg, oid, keep, scale):
    """Visual geoms (textured meshes, z-up, centred, standing on z=0) and all their vertices."""
    import trimesh
    sc = trimesh.load(os.path.join(ROOT, "assets", "objects", oid, oid + ".gltf"), force="scene")
    parts = []
    for node in sc.graph.nodes_geometry:
        if keep and not node.startswith(keep):
            continue
        T, gname = sc.graph[node]
        g = sc.geometry[gname].copy()
        g.apply_transform(T)
        V = np.asarray(g.vertices, float) * scale
        parts.append((g, np.c_[V[:, 0], -V[:, 2], V[:, 1]]))                       # glTF y-up -> z-up
    allv = np.vstack([v for _, v in parts])
    lo, hi = allv.min(0), allv.max(0)
    shift = np.array([-(lo[0] + hi[0]) / 2, -(lo[1] + hi[1]) / 2, -lo[2]])
    geoms, faces, n = [], [], 0
    for g, V in parts:
        V = V + shift
        faces.append(np.asarray(g.faces, np.int64) + n)
        n += len(V)
        mat = getattr(g.visual, "material", None)
        img = getattr(mat, "baseColorTexture", None)
        uv = getattr(g.visual, "uv", None)
        tex = None
        if img is not None and uv is not None:
            tex = os.path.join(pkg.out, "textures", f"obj_{oid}_{len(geoms)}.png")
            img.convert("RGB").save(tex)
        mn = pkg.mesh(V, np.asarray(g.faces, np.int64), np.asarray(uv, float) if tex else None)
        geoms.append(f'<geom type="mesh" mesh="{mn}" material="{pkg.material(("o", oid, len(geoms)), [0.8, 0.8, 0.8, 1], tex)}" '
                     f'contype="0" conaffinity="0" group="1" density="0"/>')
    return geoms, allv + shift, np.vstack(faces)


def house_objects(pkg, rm, info):
    """One of each object in the room it belongs to (scene rooms), on open floor the rover can reach from a spawn,
    apart from each other and out of the rover's first path. An object never blocks a passage: the rover can
    drive around it (room for the rover between it and walls / other objects) and every place stays reachable."""
    from scipy import ndimage
    free = rm.known.astype(bool) & ~rm.occ.astype(bool)
    clear = ndimage.distance_transform_edt(free) * rm.res
    lab, _ = ndimage.label(clear > 0.2)
    sp = [(v.x, v.y, v.yaw) for v in info.spawn_points.values()]
    cell = lambda x, y: (int((y - rm.origin[1]) / rm.res), int((x - rm.origin[0]) / rm.res))
    reach = np.isin(lab, [lab[cell(x, y)] for x, y, _ in sp if lab[cell(x, y)] > 0])
    H, W = free.shape
    yy, xx = rm.origin[1] + (np.arange(H) + 0.5) * rm.res, rm.origin[0] + (np.arange(W) + 0.5) * rm.res

    def in_room(name):
        m = np.zeros_like(free)
        boxes = (info.rooms or {}).get(name)
        if boxes is None:                                      # a scene without that room: anywhere
            return ~m
        boxes = [boxes] if isinstance(boxes[0], (int, float)) else boxes
        for x0, y0, x1, y1 in boxes:
            m |= ((yy >= y0) & (yy <= y1))[:, None] & ((xx >= x0) & (xx <= x1))[None, :]
        return m

    def out_of_the_way(x, y):        # 1.2 m from a spawn, 2.5 m if it is ahead of the rover (its first path)
        for a, b, yaw in sp:
            d = math.hypot(x - a, y - b)
            ahead = math.cos(math.atan2(y - b, x - a) - yaw) > 0.8
            if d < 1.2 or (ahead and d < 2.5):
                return False
        return True

    seeds = [cell(x, y) for x, y, _ in sp]
    nav = reach.copy()                                         # where the rover's centre can be, objects included

    def keeps_passages(x, y, rad):
        disk = ((yy[:, None] - y) ** 2 + (xx[None, :] - x) ** 2) < (rad + 0.25) ** 2
        rest = nav & ~disk
        lab2, _ = ndimage.label(rest)
        keep = np.isin(lab2, [lab2[c] for c in seeds if lab2[c] > 0])
        return int(rest.sum() - keep.sum()) < 20, disk       # nothing but a few cells cut off

    rng = np.random.default_rng(11)
    placed, out = [], []                                       # (x, y, radius)
    for n, (oid, keep, scale, kg, shape, room) in enumerate(OBJECTS):
        if not os.path.exists(os.path.join(ROOT, "assets", "objects", oid)):
            continue
        geoms, V, F = object_parts(pkg, oid, keep, scale)
        rad = float(np.hypot(V[:, 0], V[:, 1]).max())
        spot = None
        names = [nm for nm in room.split("|") if nm in (info.rooms or {})] or ["*"]
        for name, margin in [(nm, mg) for nm in names           # "a|b": room a, else room b
                             for mg in (0.55, 0.45, 0.3, 0.15)]:     # 0.45: room for the rover on every side, with margin
            cand = np.argwhere(nav & in_room(name) & (clear > rad + margin))
            for _ in range(300 if len(cand) else 0):
                j, i = cand[rng.integers(len(cand))]
                x, y = float(xx[i]), float(yy[j])
                if all(math.hypot(x - a, y - b) > rad + r + 0.45 for a, b, r in placed) and out_of_the_way(x, y):
                    ok, disk = keeps_passages(x, y, rad)
                    if ok:
                        spot = (x, y)
                        nav &= ~disk
                        break
            if spot:
                break
        if spot is None:
            print(f"no room for {oid} in {room}")
            continue
        x, y = spot
        placed.append((x, y, rad))
        fl = FLOOR_MU * kg * 9.81
        yaw = rng.uniform(-math.pi, math.pi)
        vis = "".join(geoms)
        if shape == "ball":                                    # rolls: little resistance, spins about its centre
            r = float(V[:, 2].max()) / 2
            fl = 0.04 * kg * 9.81
            slide = "".join(f'<joint type="slide" axis="{ax}" damping="{0.5 * kg:.3f}" frictionloss="{fl:.3f}"/>' for ax in ("1 0 0", "0 1 0"))
            out.append(f'<body name="obj{n}_{oid}" pos="{x:.3f} {y:.3f} {r + 0.005:.4f}">{slide}'
                       f'<joint type="ball" damping="{0.002 * kg:.4f}"/>'
                       f'<geom type="sphere" size="{r:.4f}" mass="{kg}" group="3" rgba="0.2 0.4 1 0.3" friction="0.6 0.01 0.01"/>'
                       f'<body pos="0 0 {-r:.4f}">{vis}</body></body>')
        else:
            boxes = footprint_boxes(V, F)
            area = sum(hx * hy for _, _, hx, hy in boxes)
            body = "".join(f'<geom type="box" pos="{cx:.4f} {cy:.4f} 0.06" size="{hx:.4f} {hy:.4f} 0.06" group="3" '
                           f'mass="{kg * hx * hy / area:.5f}" rgba="0.2 0.4 1 0.3" friction="0.6 0.01 0.01"/>'
                           for cx, cy, hx, hy in boxes)
            slide = "".join(f'<joint type="slide" axis="{ax}" damping="{0.5 * kg:.3f}" frictionloss="{fl:.3f}"/>' for ax in ("1 0 0", "0 1 0"))
            out.append(f'<body name="obj{n}_{oid}" pos="{x:.3f} {y:.3f} 0.005" euler="0 0 {yaw:.3f}">{slide}'
                       f'<joint type="hinge" axis="0 0 1" damping="{0.05 * kg:.3f}" frictionloss="{0.3 * fl * rad:.3f}"/>'
                       f'{body}{vis}</body>')
    return out


def footprint_boxes(V, F, top=0.12, res=0.01):
    """Collision shape of an object: what its surface covers between the floor and the rover's height, as boxes
    (cx, cy, hx, hy). So the rover passes between the legs of a chair, and the lidar sees the legs."""
    import trimesh
    mesh = trimesh.Trimesh(V, F, process=False)
    points = trimesh.sample.sample_surface(mesh, int(mesh.area * 100000) + 2000, seed=0)[0]
    points = points[(points[:, 2] > 0.004) & (points[:, 2] < top)]
    origin = points[:, :2].min(0)
    ij = ((points[:, :2] - origin) / res).astype(int)
    occ = np.zeros((ij[:, 1].max() + 1, ij[:, 0].max() + 1), bool)
    occ[ij[:, 1], ij[:, 0]] = True
    return collision_boxes(SimpleNamespace(occ=occ, origin=origin, res=res))


def convert(map_json, out):
    with open(map_json, encoding="utf-8") as fh:
        m = json.load(fh)
    cfg = dict(m.get("scene", m))
    flat = cfg.pop("camera_light", None) == "flat"
    world = World()
    scene = make_scene(cfg)
    info = scene.build(world)
    os.makedirs(out, exist_ok=True)
    pkg = Pkg(out, flat)

    bodies = []
    for b in world.bodies.values():
        geoms = visual_geoms(pkg, b.shapes)
        if geoms:
            bodies.append(f'<body pos="{f(b.pos)}" quat="{wxyz(b.orn)}">\n      ' + "\n      ".join(geoms) + "\n    </body>")

    rover = rover_xml(pkg)
    x0, y0, x1, y1 = info.bounds
    grid = world.grid((x0 - 1, y0 - 1, x1 + 1, y1 + 1), COLLIDE_RES, max(0.03, world.floor_cut), COLLIDE_TOP)
    cols = collision_boxes(grid)
    col_xml = "\n    ".join(
        f'<geom type="box" pos="{cx:.4f} {cy:.4f} {COLLIDE_TOP / 2}" size="{hx:.4f} {hy:.4f} {COLLIDE_TOP / 2}" group="3" rgba="1 0 0 0.3"/>'
        for cx, cy, hx, hy in cols)
    floor = (f'<geom name="floor" type="plane" pos="{(x0 + x1) / 2:.3f} {(y0 + y1) / 2:.3f} 0" '
             f'size="{(x1 - x0) / 2 + 3:.2f} {(y1 - y0) / 2 + 3:.2f} 0.1" group="3" rgba="0.5 0.5 0.5 1"/>')
    xml = f"""<mujoco model="{info.name}">
  <compiler balanceinertia="true" angle="radian" meshdir="." texturedir="."/>
  <option timestep="0.004" gravity="0 0 0" integrator="implicitfast"/>
  <statistic extent="6"/>
  <visual><map znear="0.0033" zfar="8.4" shadowscale="0.6"/><global offwidth="1280" offheight="960"/><quality shadowsize="4096" offsamples="8"/>
    <headlight ambient="{'0.3 0.3 0.3' if flat else '0.22 0.22 0.23'}" diffuse="0 0 0" specular="0 0 0"/></visual>
  <asset>
    <material name="lampshade" rgba="1 0.97 0.9 1" emission="1"/>
    <texture type="skybox" builtin="flat" rgb1="0.78 0.82 0.88" rgb2="0.78 0.82 0.88" width="32" height="32"/>
    {chr(10).join('    ' + a for a in pkg.assets).strip()}
  </asset>
  <worldbody>
    {floor}
    {chr(10).join('    ' + b for b in bodies).strip()}
    {col_xml}
    {rover}
  </worldbody>
  <actuator>
    <velocity name="vx" joint="rover_x" kv="300" ctrlrange="-3 3" forcerange="-14 14"/>
    <velocity name="vy" joint="rover_y" kv="300" ctrlrange="-3 3" forcerange="-14 14"/>
    <velocity name="wz" joint="rover_yaw" kv="30" ctrlrange="-6 6" forcerange="-10 10"/>
  </actuator>
</mujoco>
"""
    with open(os.path.join(out, "scene.xml"), "w", encoding="utf-8") as fh:
        fh.write(xml)
    rm = RawMap.from_world(world, info, res=0.05)
    if world.floor_cut > 0:                                  # scans: nothing under the house floor = outside, block it
        void = outside_mask(os.path.join(out, "scene.xml"), (x0 - 1, y0 - 1, x1 + 1, y1 + 1))
        block(grid, void)
        block(rm, void)
        new_cols = collision_boxes(grid)
        new_xml = (chr(10) + "    ").join(
            f'<geom type="box" pos="{cx:.4f} {cy:.4f} {COLLIDE_TOP / 2}" size="{hx:.4f} {hy:.4f} {COLLIDE_TOP / 2}" group="3" rgba="1 0 0 0.3"/>'
            for cx, cy, hx, hy in new_cols)
        xml = xml.replace(col_xml, new_xml)
        if info.name == "hssd_house_long":
            n0 = len(pkg.assets)
            objs = house_objects(pkg, rm, info)
            xml = xml.replace("  </asset>", "".join("    " + x + chr(10) for x in pkg.assets[n0:]) + "  </asset>", 1)
            xml = xml.replace("  </worldbody>", "".join("    " + o + chr(10) for o in objs) + "  </worldbody>", 1)
            print(f"{len(objs)} objects")
        with open(os.path.join(out, "scene.xml"), "w", encoding="utf-8") as fh:
            fh.write(xml)
        cols = new_cols
    xml = open(os.path.join(out, "scene.xml"), encoding="utf-8").read()
    xml = xml.replace("  </worldbody>", room_lamps(os.path.join(out, "scene.xml"), rm) + "  </worldbody>", 1)
    with open(os.path.join(out, "scene.xml"), "w", encoding="utf-8") as fh:
        fh.write(xml)
    rm.save(os.path.join(out, "map"))
    with open(os.path.join(out, "scene.json"), "w", encoding="utf-8") as fh:
        json.dump({"name": info.name, "bounds": info.bounds, "flat": flat, "floor_cut": world.floor_cut,
                   "spawn_points": {k: asdict(v) for k, v in info.spawn_points.items()},
                   "objects": [asdict(o) for o in info.objects], "rooms": info.rooms,
                   "overview_camera": [info.overview_camera[0], info.overview_camera[1], info.overview_camera[2],
                                       list(info.overview_camera[3])]}, fh, indent=1)
    print(f"{info.name}: {len(bodies)} visual bodies, {len(cols)} collision boxes -> {out}")


if __name__ == "__main__":
    convert(sys.argv[1], sys.argv[2])
