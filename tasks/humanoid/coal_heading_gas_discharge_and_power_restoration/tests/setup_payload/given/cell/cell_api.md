# Cell API (`cell`), version mine-cell/0.1

Your program `/home/user/submission/recovery.py` exposes `solve(cell) -> None`. `cell` is a proxy
(`mine_client.client.Cell`, in `~/given/lib/mine_client/`): every method is one JSON-lines request
`{"id": n, "method": ..., "params": {...}}` answered by `{"id": n, "result": {...}}` or
`{"id": n, "error": "...", "detail": "..."}` (the proxy raises `CellError` on an error). Nothing moves between
requests: only `step` (and a tool or service call that takes simulated time) advances time.

| call | returns | notes |
|---|---|---|
| `describe()` | the static facts: the robot, its joints and their ranges and torque limits, the control limits, the grasp site, the grip limits, the cameras (intrinsics, mounts, noise), the robot's lights and belt tools, its methane cut-off, the camera budget, the navigation stack's footprint, budgets, safety thresholds | static for the episode; nothing about the episode's stoppage, gas or cavities |
| `get_state()` | `sim_time`, `done`, `robot`: `base_pose` [x, y, yaw] (localised, noisy), `stand_height`, `base_moving`, the motor state of the waist, the arms and the hands (`q`, `dq`, `tau_est`: {joint name: value}), `hands: {left/right: {closed, tactile_N, grasp_pose_in_robot, ik_residual}}`, `nav` {`status`, `goal`, `remaining_m`, and `reason` when blocked}, `methane_pct` and `methane_alarm` (the robot's own sensor), `tools` {`pole_length_m`, `pole` (holster / hand / loose), `detector` (where the portable alarm is)} | see `cell_manual.md` |
| `command(**targets)` | `{"ok": true, "notes": [...]}` (and `nav` for a `nav_goal`: `{ok, length_m}` or `{ok: false, error}`) | any subset of the targets below; each target is held until replaced |
| `step(n_ticks)` | `sim_time`, `done`, `events` | advances `n_ticks` x 10 ms (1 <= n_ticks <= 500); `events`: only `safety:<what>` and `episode_over` |
| `get_camera(name, depth=True)` | `camera`, `width`, `height`, `rgb_png_b64`, `intrinsics`, `pose_in_site` {`position`, `rotation` (3 x 3, columns = the image's x right, y down, z forward axes in the mine frame)}, `sim_time`, `exposure_gain` (the auto-exposure's final gain), and with depth `sensor_depth_u16_mm_b64` (0 = no reading), `depth_unit_m`, `depth_invalid_value` | `name`: `head`, `wrist_left`, `wrist_right`; at most 2400 frames per episode, then `{"error": "camera_budget"}`; `{"error": "camera_unavailable"}` if the renderer fails (the grader then does not score the run: an infrastructure failure, never your score) |
| `tool("pole", action="extend", length_m=L)` | `{"ok": true, "eta_s"}` or `{"error": "pole_not_held"}` | the sampling pole held in a hand: its extension to L (1.0 - 2.5 m) at 0.25 m/s, while the sim steps |
| `tool("pole", action="hang_detector" / "unhook_detector" / "attach_detector")` | `{"ok": true}` or `{"error": ..., "distance_m"}` | the portable alarm from the pole's hook onto the mixing point's roof hook (its ring within 25 mm of the hook's catch), back (the pole's hook within 50 mm of its ring), or from a hand onto the pole's hook |
| `tool("gas", action="sample", source="pole" or "inlet")` | `{"ok": true, "ch4_pct", "co2_pct", "o2_pct", "sim_time"}` or `{"ok": false, "error": "moved_during_sample"}` | an 8 s draw at the pole's tip (the pole held in a hand) or the robot's chest inlet; the cell steps the 8 s |
| `tool("detector", action="read")` | `{"ok": true, "ch4_pct", "peak_pct", "alarm", "where", "sim_time"}` | the portable alarm, by radio: its reading, its peak since it was last hung on a roof hook, where it is |
| `tool("ejector", action="couple", which="ejector" or "ejector2", outlet="A1".."A5")` | `{"ok": true, "outlet"}` or `{"error": "hand_not_at_nipple" / "hose_too_short" / "no_such_outlet"}` | an ejector's hose onto an air outlet's nipple: a hand within 0.25 m of the nipple, the ejector within 30 m |
| `mine(method, **params)` | the service's reply (`~/given/mine/services_api.md`) | the mine's services: the order, the plan, the survey, the KJ screen and its history, the dispatcher's messages, requests and reports; each call takes its own simulated time, during which the robot holds its commands |
| `finish()` | `{"ok": true}` | ends the episode; the grader then reads the mine's state and log |

`command` targets (`cell_manual.md`, the robot):

| key | value |
|---|---|
| `nav_goal` | [x, y, yaw] in the mine frame, or `null` to stop: the navigation stack plans a path round the obstacles it knows and walks it (`get_state()["robot"]["nav"]`); it does not open doors |
| `base_velocity` | [vx, vy, wz] in the robot's heading frame (cancels a goal) |
| `base_goal` | [x, y, yaw] in the mine frame, or `null` to cancel: a straight-line approach without obstacle avoidance |
| `stand_height` | metres, 0.48 - 0.80 |
| `waist` | [yaw, roll, pitch] joint targets |
| `left_arm`, `right_arm` | `{"q": [7 joint targets]}`, `{"pose": [x, y, z, qw, qx, qy, qz], "frame": "base" or "room", "path": "line" or "joint"}` (the grasp site's target pose) or `{"pos": [x, y, z], "frame": ..., "path": ...}` (its position, the wrist free); `frame` defaults to `"base"`, `path` to `"line"` |
| `left_hand`, `right_hand` | `"open"` or `"close"` |

`mine_client.client.decode_frame(reply)` returns `(rgb uint8 H x W x 3, depth float32 H x W in metres with NaN where
the sensor reported nothing)`.

Malformed parameters (a wrong type or shape, an unknown key, a number that is not finite or exceeds 1000 in magnitude,
more than one of `nav_goal` / `base_goal` / `base_velocity` in the same `command`, an arm target with other than
exactly one of `q` / `pose` / `pos`) answer `{"error": "bad_params", "detail": "..."}` and change nothing. Any other
method answers `{"error": "forbidden"}`, does nothing and is counted as an illegal call.

## Running a program

* Graded episodes: the grader launches your program itself (see the instruction): the client's `main()` imports
  `recovery` from the current directory and calls `solve(cell)` on a cell connected to the program's stdin / stdout,
  then calls `finish()`. `print()` goes to stderr.
* There is no practice cell. `Cell(send, recv)` takes any pair of line functions, so you can drive a stand-in of your
  own; `load_frame(path)` reads a survey photo (`~/given/cell/survey/`) as a `get_camera` reply.
