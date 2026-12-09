# Scenes and 3D assets

## Where scenes come from

| Source | Folder | Notes |
|---|---|---|
| Office (procedural) | `maps/office_training.json` | built by `arena/world.py` + `arena/scenes/` |
| HSSD houses, Replica, ReplicaCAD scans | `assets/scans/<name>/` (`map.json` + a mesh) | scanned or modelled homes, decimated |
| Household objects | `assets/objects/<id>/` (ignored by git) | Poly Haven glTF, fetched with `tools/get_objects.py` |

`tools/convert_all.py` runs `tools/world_to_mjcf.py` on each source and writes a **scene package** to
`build/scenes/<name>/`:

```
scene.xml        MJCF model: visual meshes, collision boxes, rover, lamps, objects (long house)
scene.json       ground truth: bounds, spawn_points, objects, rooms (never sent to agents)
meshes/ textures/
map/             map.pgm + map.yaml (ROS map_server), map.png, map_points.npy/.csv; see arena/mapdata.py
```

The rover XML is the same in every scene, so **every scene has to be converted again after a rover change**.
The `world.py` and `scenes/` modules are used only by this offline converter.

## Poly Haven (household objects)

- Site: https://polyhaven.com/models. License **CC0**: free to use with no attribution, though we credit it anyway.
- API: `https://api.polyhaven.com/files/<id>` returns the files per format and resolution. We take
  `gltf → 1k → gltf` plus its `include` map (the .bin buffer and textures). `get_objects.py` accepts only URLs on
  `dl.polyhaven.org` and relative paths without `..`.
- Docs: https://github.com/Poly-Haven/Public-API
- The objects list lives in `OBJECTS` in `tools/world_to_mjcf.py`: `(id, node-name prefix, scale, kg, "hull"|"ball", room)`.
  `room` is a name from the scene's `rooms` (`"a|b"`: room a, else room b); a scene without that room places it anywhere.
  The prefix picks one model out of a set file (for example a single pillow from `throw_pillows_01`).

## glTF → MJCF (`object_parts`)

- glTF is **y-up**, MuJoCo is **z-up**: vertices map as `(x, y, z) → (x, −z, y)`.
- Each object is centred, set on z = 0 and scaled, then written as `.obj` mesh assets plus PNG textures
  (`textures/obj_<id>_<n>.png`). It is placed (seed 11) in its room, on floor reachable from a spawn point,
  away from walls and other objects so the rover can drive around it, never where it would cut off part of the
  house, at least 1.2 m from spawn points and 2.5 m from the area in front of one.

## Scene source options (`assets/scans/<name>/map.json`, `"scene"`)

- `rooms`: `{"kitchen": [x0, y0, x1, y1], "hallway": [[...], [...]]}` in world metres. Read off a top-down render;
  goes into `scene.json` as ground truth and decides where objects go. Only the long house has them so far.
- `drop_meshes`: glTF mesh names left out of the visuals (the long house drops a purple rug that flickered).
- Flat floor decals (rugs, mats under 1.5 cm and 15 m²) are lifted 5 mm so they do not z-fight with the floor.

## trimesh

- Docs: https://trimesh.org. We use it to load glTF scenes (`trimesh.load(..., force="scene")`), to bake node
  transforms, and to make **convex hulls** for collisions (`trimesh.PointCloud(V).convex_hull`). MuJoCo needs convex collision
  meshes anyway: it hulls any mesh on its own, but a ready hull keeps the vertex count small.

## Pillow

- Docs: https://pillow.readthedocs.io. We use it for JPEG encoding of the live streams and the lens warp
  (`Image.transform(size, Image.MESH, mesh, BILINEAR)`: one C call), and to save textures.
