# Architecture

```
 browser (webui.html)                web_node (HTTP :8080 API, :8081 MJPEG)            sim_node (MuJoCo)
  map canvas, chat, keys  ── POST ──▶  /arena/chat /arena/ui /cmd_vel /arena/view_cmd ──▶  physics 250 Hz
  poll /api/state 10 Hz   ◀── JSON ──  /arena/state /arena/info                      ◀──  control tick 10 Hz
  canvas MJPEG x2         ◀── JPEG ──  /arena/live/view /arena/live/camera           ◀──  live pictures 30 Hz
                                                                                         ▲          │
                                       agent_node (agents/<x>.py)         /arena/action  │          │ /arena/state
                                       act(obs) in a worker thread  ─────────────────────┘ ◀────────┘ /camera/*
```

## sim_node main loop (`run`)

Each 0.1 s control tick:

1. Handle ROS callbacks: actions, chat, UI clicks, view commands.
2. `control_tick`: take a photo if one was asked for, answer pixel queries, build and publish `/arena/state`,
   `/odom` and `/tf`, write `log.jsonl`, and step the `go_to` navigator (`arena/navmap.py`). A lidar scan (240 rays at
   6 cm height, internal, not given to agents) feeds the planner: cells near a seen movable object are blocked for 15 s and the path is replanned
   around them; if objects close the only way, it plans as if they were not there. Planning clearance is the
   rover's real size (0.15 m from its centre) plus a preferred 0.15 m from walls.
3. Three slices of physics (25 × 4 ms steps in all). After each slice the live pictures are rendered, but only
   if the sim is not behind the wall clock. Physics is never skipped, pictures are.

Real time: the loop sleeps when ahead. `--fast` drops the wall clock and makes the simulation wait while the agent thinks.

## Robot model

The robot is a kinematic-ish planar rover: velocity actuators on x, y and yaw, with force limits (14 N) and
acceleration ramps (2.5 m/s², 14 rad/s² speeding up; 5 m/s², 60 rad/s² braking, so it stops ~2° after a key is let go). Top speed is 0.9 m/s and 2.6 rad/s. `/cmd_vel` holds for 0.6 s.
Bump = a penetrating contact on the rover box.

The wheels spin and the body shakes in proportion to the **measured** motion. Both are for looks only, so
pushing against a wall shows no spin.

## 3D view (chase camera)

- It starts in front of the rover, a little to its right. Its yaw trails the rover heading with a 0.1 s time
  constant. Mouse drag adds azimuth and elevation offsets, and the wheel sets the distance.
- `clear_view` casts rays from the rover to the camera position. If the view is blocked it swings round to the
  nearest clear direction (in 15° steps) or pulls in. It never swings while the user is orbiting (for 1.5 s
  after a drag).
- The look point sits ahead of and above the rover, so the rover appears low in the frame.
- `clear_lens` comes closer when furniture would be right in front of the camera and fill the picture.

## Web map

The scene map shows the green dashed `go_to` path, the rover box with its heading arrow, and blue points where
the lidar hits a movable object.

## Run outputs (`output/sandbox_<time>/` or `--out`)

```
summary.json                distance, collision ticks, final pose, LLM usage, human messages, reports
scene_ground_truth.json     copy of scene.json
participant/log.jsonl       one line per tick: gt_pose, cmd, collided, nav (+ path, human)
participant/tools.jsonl     each command and its result (go_to, look, pixel_to_map, report, error, ...)
participant/agent/          the agent's private folder; map/ is the map it was given
```
