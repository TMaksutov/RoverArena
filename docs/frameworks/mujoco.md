# MuJoCo in RoverArena

We use MuJoCo **3.17** (`pip install mujoco`), the Python bindings only: no viewer, no `dm_control`.
Official docs: https://mujoco.readthedocs.io (XML reference: `/en/stable/XMLreference.html`,
Python bindings: `/en/stable/python.html`, API functions: `/en/stable/APIreference/APIfunctions.html`).

This page covers only what the arena uses, and the traps we hit.

## Model (`build/scenes/<name>/scene.xml`, written by `tools/world_to_mjcf.py`)

```xml
<option timestep="0.004" gravity="0 0 0" integrator="implicitfast"/>
```

- **Gravity is off.** The rover and every movable object stay on the floor because their joints only allow planar
  motion (slide x, slide y, hinge z). The floor plays no part in contacts, so we save the floor contacts and any
  wobble.
- **implicitfast** keeps the stiff velocity actuators stable at a 4 ms step. The sim runs 25 steps per 10 Hz control tick.
- **Geom groups.** Group 1 holds the visual meshes (`contype=0 conaffinity=0`: they never collide). Group 2 is the
  rover's own body, which its camera hides. Group 3 holds the collision shapes: boxes for the walls and furniture,
  the rover box, convex hulls and spheres for the objects. Group 3 is not rendered.
- **Rover** (`rover_xml`): the body `rover` has joints `rover_x`, `rover_y` (slide) and `rover_yaw` (hinge), plus
  the box `rover_col`. Its child body `chassis` holds the look-only joints `shake_z/roll/pitch`, the camera
  `front`, the visual meshes and the 4 wheel hinges. These joints are put in a child body on purpose: contacts on
  the rover box can then never push them. The sim also overwrites them after every `mj_step`.
  qpos layout: `0..2` pose, `3..5` shake, `6..9` wheels, then the objects.
- **Actuators**: `<velocity kv=300 forcerange=±14 N>` on x and y, and `kv=30, ±10 N·m` on yaw. The force limit is
  what makes heavy objects hard to push.
- **Movable objects** (`house_objects`): the body name starts with `obj`. Joints: slide x/y with
  `frictionloss = μ·m·g` (μ = 0.4), standing in for floor friction because gravity is off, plus some `damping`.
  Objects are `hull` (a convex hull from trimesh, plus a hinge) or `ball` (a sphere with a `ball` joint; the sim
  turns it by hand so it looks rolled).
- **Lights**: an ambient head light and four fixed directional lights without shadows, the same in every room.
  The ceiling lamps are only glowing discs.

## Runtime calls we use

| What | Call | Notes |
|---|---|---|
| step | `mujoco.mj_step(m, d)` | `d.ctrl[0:3]` = world vx, vy, yaw rate (the sim rotates the body command) |
| contacts | `d.ncon`, `d.contact[i].geom1/geom2/dist` | bump = any contact on a rover geom with `dist < 0` |
| one ray | `mj_ray(m, d, pnt, vec, geomgroup, flg_static, bodyexclude, geomid)` | `front_m` (3 rays), chase camera wall check |
| many rays | `mj_multiRay(m, d, pnt, vec, geomgroup, flg_static, bodyexclude, geomid, dist, None, nray, cutoff)` | the 240-ray "lidar" for the blue points on the web map |
| render | `mujoco.Renderer(m, h, w)`; `update_scene(d, camera=…, scene_option=opt)`; `render()` | one renderer for the robot camera, one for the 3D view |
| depth | `enable_depth_rendering()` … `disable_depth_rendering()` | metres along the view axis, up to the far plane |
| free camera | `MjvCamera` with `type=mjCAMERA_FREE`, `lookat`, `distance`, `azimuth`, `elevation` | chase view |
| quaternions | `mju_axisAngle2Quat`, `mju_mulQuat`, `mju_normalize4` | turning the ball |

## Traps (learned the hard way)

1. **Rays skip invisible geoms.** `mj_ray` and `mj_multiRay` ignore geoms whose `rgba` alpha is 0, and geoms
   outside `geomgroup`. Collision geoms therefore need alpha > 0 (we use 0.3). They still don't show, because
   group 3 is not rendered.
2. **OpenGL draws at most 8 lights**, even though the model may have up to `mjMAXLIGHT` = 100. So the lamps do
   not light the rooms: lights per lamp would have to be switched while driving.
3. **Directional-light shadows did not render** in our offscreen setup. Use spot lights if you need shadows.
4. **Contacts push every dof in the kinematic tree.** With the shake joints in the rover body itself, wall
   contacts drove them and the rover sank 7 cm into furniture. Keep look-only joints in a child body, and also
   overwrite their `qpos`/`qvel` after each step.
5. **Renderer = an OpenGL context**: create it lazily in the thread that renders (the sim thread), never in a
   ROS callback thread.
6. `MjvOption` and other structs are cheap but not free: build them once and reuse them.
7. **Far clip plane = `<map zfar>` × `<statistic extent>`** (both relative). With zfar 3.4 and extent 6 it was 20 m,
   so the far end of the 25 m long house was cut off and the light skybox showed as white walls. Now
   zfar 8.4 → 50 m; the sim reads the value from the model for depth "nothing there".
8. Python `mj_name2id` and `m.body("name").id` both work. Prefer the named accessors for readability.

## Speed (hssd_house_long, this PC)

physics 25 steps ≈ 3.6 ms per tick · 3D view render 4.6 ms + JPEG 2–5 ms · robot camera 2 ms (+3 ms depth)
· lens warp 4.5 ms · lidar scan 3.6 ms (only while the web UI is connected). Measure again with a script that
times `SimNode.render_view`, `render_cam`, `lens`, `physics` and `control_tick` on a loaded scene.
