# Ready-made scan scenes

Scanned/baked/CAD indoor scenes that load through the normal `"type": "mesh"` scene
(arena/scenes/mesh_scene.py). The procedural office (`"type": "office"`) is unchanged and
stays the default.

| folder | what | license |
|---|---|---|
| `replica_apartment_1/` | Real RGB-D scan of an apartment (Replica dataset, decimated, from `ai-habitat/habitat_test_scenes` on Hugging Face). Most photographic; dark lighting, some holes in walls/floor. | **CC BY-NC 4.0: non-commercial use only** |
| `replicacad_baked_00/` | ReplicaCAD apartment with baked lighting (`ai-habitat/ReplicaCAD_baked_lighting`, stage `Baked_sc0_staging_00`). Clean, bright, but looks CAD-made. | **CC BY-NC 4.0** (see LICENSE.txt) |
| `hssd_flat_small/` | HSSD scene 104862660_172226844: small flat (~114 m2 floor). | **CC BY-NC 4.0** |
| `hssd_house_courtyard/` | HSSD scene 106366434_174226881: one-storey house (~200 m2). | **CC BY-NC 4.0** |
| `hssd_house_long/` | HSSD scene 108294816_176710461: long house, row of bedrooms (~180 m2). | **CC BY-NC 4.0** |
| `hssd_house_square/` | HSSD scene 102815835: square house with covered porch (~200 m2). | **CC BY-NC 4.0** |
| `hssd_house_garage/` | HSSD scene 102344403: big house with garage; yard is open, robots can drive outside. | **CC BY-NC 4.0** |

HSSD scenes (Khanna et al., "Habitat Synthetic Scenes Dataset", CVPR 2024) are built from
`hssd/hssd-hab` on Hugging Face with tools/hssd_import (furniture merged in, doors removed).

Citation for ReplicaCAD: Szot et al., "Habitat 2.0: Training Home Assistants to Rearrange their
Habitat", NeurIPS 2021. Replica: Straub et al., "The Replica Dataset", 2019.

## Run

Pick the scene on the `start.bat` page, or from the command line:

    .venv\python.exe run_arena.py --map assets/scans/replica_apartment_1/map.json
    .venv\python.exe run_arena.py --map assets/scans/replicacad_baked_00/map.json --duration 15

Each folder's `map.json` is a normal map file.

Building new HSSD scenes needs `tools/hssd_import`, which is not in this repository.

## Add your own scan

1. Put an `.obj` (+ `.mtl` + textures) or an uncompressed `.glb` in `assets/scans/<name>/`.
   three.js draws the file as it is; the arena reads its triangles for collisions and the map
   (no extra packages). Draco/meshopt GLB is not supported.
2. Copy one of the `map.json` files and set `visual`, `y_up` (false if the file is already Z-up),
   `position` (lift/lower so the scan floor sits at z≈0), `bounds` and `spawn_points` (x, y, yaw°).
3. `"floor_visible": false` hides the arena's flat floor so cameras see the scan's own floor.
4. `"collision_floor_cut": 0.06` (metres): solid parts of the scan below that height are floor and
   do not stop the robot, otherwise a bumpy scanned floor counts as constant collisions. Raise it
   (the apartment uses 0.12) if robots still bump at rest; obstacles lower than the cut become
   drive-through.

## Map

Every run writes the occupancy map the brains get (`<run>/map/`, built by `arena/mapdata.py` from
the same collision shapes). Scan scenes have no room or object labels (the ReplicaCAD stage is one
mesh), so rooms/objects for the semantic map must be annotated by hand in map.json if needed.
