# Ready-made scan scenes

Scanned, baked or modelled homes. Each folder's `map.json` is a scene of `"type": "mesh"`
(arena/scenes/mesh_scene.py); `maps/office_training.json` is the procedural office.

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

`start.bat` converts every folder here to a scene in `build/scenes/<folder>/` and lists them on the page. After a
change, convert again:

```powershell
$env:MAMBA_ROOT_PREFIX="C:\n"; tools\micromamba.exe run -p C:\r4 python tools\convert_all.py
```

Building new HSSD scenes needs `tools/hssd_import`, which is not in this repository.

## Add your own scan

1. Put an `.obj` (+ `.mtl` + textures) or an uncompressed `.glb` in `assets/scans/<name>/`.
   The converter draws the file as it is and reads its triangles for collisions and the map.
   Draco/meshopt GLB is not supported.
2. Copy one of the `map.json` files and set `visual`, `y_up` (false if the file is already Z-up),
   `position` (lift/lower so the scan floor sits at z≈0), `bounds` and `spawn_points` (x, y, yaw°).
3. `"floor_visible": false` hides the arena's flat floor so cameras see the scan's own floor.
4. `"collision_floor_cut": 0.06` (metres): solid parts of the scan below that height are floor and
   do not stop the robot, otherwise a bumpy scanned floor counts as constant collisions. Raise it
   (the apartment uses 0.12) if robots still bump at rest; obstacles lower than the cut become
   drive-through.
5. Convert (see above).

## Map

The converter writes the occupancy map the agents get (`build/scenes/<name>/map/`, built by
`arena/mapdata.py` from the same collision shapes). Scans have no room or object labels: add room boxes by hand
as `rooms` in `map.json` if you need them.
