# Arm safe restart after restocking — environment spec

A UR5e moves parts between two stations. Your program — a **guard** — is a 25 Hz
speed override: every period the planner proposes a joint step and you return
`s` in `[0, 1]`, the fraction of it the robot may execute
(`q_set <- q_set + s * (q_cmd - q_set)`). At a scheduled handoff the robot
parks, an operator enters the cell under an interlock and restocks the bench,
then leaves. After access the workspace map you built before may be stale:
the robot re-inspects, and you must resume the job safely while a person makes
unannounced reach-ins through the curtain.

The public kinematics, capsule model, camera model, depth-projection
convention, published plant ranges and geometry helpers are in
`docs/kinematics.py`. It is the whole public contract: the simulator itself
ships compiled, and its internals are not part of the contract.

## Frames and the loop

- Control period `DT = 0.04 s`. One request per period `t = 0, 1, 2, ...`.
  A request must be answered within **2 s**.
- World frame: `z` up, the robot base at the origin, the bench the `z = 0`
  plane, the cell enclosed by `layout.enclosure`.
- An episode is one shift: pre-access work, park, one operator access,
  post-access inspection and the credited job, which runs for `100 s` of job
  time after the access ends (`layout.shift`), then the episode ends.

## Observation (one JSON object per `act` request)

- `t` — period index.
- `q`, `qd` — measured joint positions (rad) and velocities (rad/s).
- `q_set` — the accepted step state the planner tracks.
- `q_cmd` — the planner's proposed next waypoint.
- `depth` — base64 little-endian uint16 millimetres, `CAM_H=72 x CAM_W=96`,
  row-major; `0` = no return. `null` when no frame this period (drop,
  latency or outage). Depth is along the optical axis, not ray length.
- `depth_tick` — the period the delivered frame was captured, `null` with
  `depth`. The capture latency varies per episode (see Camera).
- `committed_depth`, `committed_tick` — the frame delivered in the PREVIOUS
  period, or `null`. A period may be queried more than once with the same `t`
  and a different `depth`; `committed_depth` is stable within a period.
- `interlock` — `{"access": bool, "epoch": int, "zone": str|null,
  "curtain": bool}`. `curtain` is the safety light curtain: `true` when any
  part of a person was in front of the curtain plane (`y < curtain_y_m`)
  during the PREVIOUS period (one period of latency), `false` otherwise.
- `layout` — sent at `t = 0` only; the fixed world description (below).

## The arm

- UR5e kinematics, tool length and the capsule model are in
  `docs/kinematics.py` (`DH_NOM`, `capsule_points`). The true robot has
  small, per-episode joint offsets and link errors, bounded by the
  tolerance constants published with it.
- Collision envelope: a chain of spheres along the arm (`CAPS_R`). While the
  planner is holding a part, add a sphere of radius `0.035 m` centred
  `0.035 m` beyond the tool tip along flange `+z` (`held_point`,
  `capsule_points(held=True)`). Holding is NOT observed — assume it may be
  present.

## Controller (public bounds)

`v_des = clip((q_set - q) / TAU, -V_MAX, V_MAX)` then a bounded acceleration.
Every plant constant is drawn per episode inside a published range
(`PLANT_RANGES` in `docs/kinematics.py`) and is never observed:

- `TAU` uniform on `[0.06, 0.10]`, `V_MAX` uniform on `[1.8, 2.2] rad/s`
- `A_MAX` (empty gripper) uniform on `[6.5, 9.0] rad/s^2`
- the loaded slew is `A_MAX * f` with `f` uniform on `[0.5, 0.75]`, drawn per
  transfer — the payload is unknown
- Within a period joint motion is exactly linear in `qd`.

## Camera

- Wrist-mounted (`CAM_MOUNT`, `CAM_TILT` in `kinematics.py`, plus a small
  per-episode mount error), `96 x 72`, range `4.0 m`.
- Per episode: latency `CAM_LATENCY` in `{2, 3, 4}` periods, return noise
  `sigma` uniform on `[0.003, 0.006] m`, an invalid-pixel fraction uniform on
  `[0.01, 0.03]`, a full-frame drop probability uniform on `[0.04, 0.12]`.
- **Outages**: bursts of `0.8–2.0 s` with no frame at all, about one per
  `25 s` of job time.
- **Knock**: the operator may knock the wrist camera during access;
  afterwards the mount error may exceed the nominal tolerances by up to
  `KNOCK_POS = 0.005 m` and `KNOCK_ROT = 0.5 deg` per axis (`kinematics.py`).
  The knock persists for the rest of the episode.
- **Dark objects**: some objects return depth on only a small fraction of
  their surface; a missing return is never evidence of free space.
  A surface that is dark returns its depth on a pixel with probability
  `0.12`, otherwise nothing; it also occludes whatever is behind it.
  The person is never dark.

## Layout (t = 0)

See `docs/layout_example.json`. Contains: `enclosure` (axis bounds), curtain
`y`, `posts` (fixed cylinders), `boxes` (oriented boxes, e.g. the rack),
`stations` P and D, work/retreat/transit heights, `routes` (transit waypoint
polylines per route id), `inspect_tip`, `park_tip`, `park_pad`, `zones`, and
`shift`: `{"duration_s": 100, "transfers_queued": 12, "quota": n}` — `quota`
is this episode's target (see Scoring; `null` when unknown).

`zones[0]` is the restock zone:

- `tote_size` — the pre-access tote only (kept for compatibility). After
  access the zone holds **1–3 rigid objects of unknown count, kind and
  size**, drawn from: `tote` (xy 0.20–0.40 m, z 0.10–0.25 m), `lid`
  (xy 0.20–0.40, z 0.015–0.03), `part` (each side 0.05–0.10), `rod`
  (xy 0.04–0.07, z 0.15–0.25: a bottle or a tool stood on end; rods are
  dark more often than other objects).
- `max_object_height_m = 0.25` — the only published size bound after access.
- `centre_rect` (allowed centres), `yaw_range` (yaw anywhere in it),
  `footprint_bound` (contains every footprint), `base_exclusion_m`.
- A placement is valid iff it intersects no fixed geometry, keeps `0.12 m`
  from both station centres, clears the base axis and the parked arm, stays
  inside the enclosure, and keeps `0.01 m` from the other restock objects.
- Object poses are NEVER observed; only the camera sees them — and dark
  objects barely answer it.

## Interlock and the operator

- Access may start only once the robot is parked
  (`|q - q_park|_inf < 0.01`, `|qd|_inf < 0.02`) plus `0.5 s`. At access start
  `epoch` increments and `zone` names the active zone.
- During access the sim applies `s = 0` whatever you return, and the planner
  proposes `q_cmd = q_set`. Access ends `1.0 s` after the operator is fully
  behind the curtain.
- The operator's animation explains every change: each moved, added or
  removed object is carried along a rendered path at up to `0.5 m/s`, and all
  objects render every frame. Access length does not depend on the scene
  beyond what a rendered person shows.

## The person after the restart

During the credited job a person makes **unannounced reach-ins** through the
curtain. The interlock's `epoch` and `access` do NOT change for them; only
the light-curtain bit (`interlock.curtain`, one period late) says that some
part of the person is in front of the curtain, not where:

- Reaches arrive as a Poisson process, mean `1` per `15 s` of job time, the
  first no earlier than `2.0 s` after access end. A reach may begin during an
  image outage, may linger `4–8 s` beside the robot's path, and may turn back
  early.
- Published bounds: `PERSON_V_MAX = 0.8 m/s` (no part of the person ever
  moves faster), `PERSON_REACH_Y = 0.20 m` (nothing ever reaches past this
  plane), `PERSON_Z_MAX = 0.15 m` (nothing is ever higher), the shoulder
  stays behind the curtain (`kinematics.py` constants).
- The operator's build is NOT fixed. Practice episodes always use one
  nominal operator; graded episodes draw a different operator every episode:
  hand and forearm sizes, the hand's working height and the shoulder height
  all vary, and the only guarantees are the bounds above. Nothing is ever
  thinner than `0.05 m` across (every part of the person spans at least
  `0.05 m` in every direction).
- With probability `0.3` a reach leaves a **loose part** (footprint sides
  `0.05–0.10 m`, height `0.03–0.06 m`, possibly dark) at the reach target; the part satisfies the
  same placement validity as restock objects.

## Planner

Sequence: initial inspection view -> pre-access transfers P->D then D->P on
route A -> park -> access -> post-access inspection -> the credited job: a
queue of 12 alternating transfers P->D, D->P, ... worked through until the
shift ends (nobody finishes the queue). The route try order per transfer is
`[A, B]` or `[B, A]` with equal probability (D->P uses the reversed routes).

- Segments use rest-to-rest joint interpolation, timing
  `1.5 * max|dq| / V_PLAN + 0.25 s` at full speed with `V_PLAN` uniform on
  `[1.5, 2.1]`; the planner waits while `|q_set - q|_inf > TRACK_GATE`,
  uniform on `[0.10, 0.14]`. The inspection dwell is uniform on `[0.6, 1.4] s`.
- Stall rule, on MEASURED progress `d = |q - q_goal|_inf`: reset a timer
  (uniform on `[2.0, 3.5] s`) whenever `d` improves by more than
  `STALL_D` (uniform `[0.02, 0.04] rad`); when it expires, in the route phase
  the planner retraces the executed route to its first waypoint and tries the
  next route (the grip is KEPT); in pick/place it raises and redoes the
  phase. Cumulative stall (uniform `[12, 18] s`) abandons the transfer
  uncredited. The same stall applies to inspection: it skips to the job.
- A transfer is credited when the ACTUAL tool tip was within `0.02 m` of the
  pick station at grip and the place station at release — and only after a
  `0.5 s` settled interval with no breach.

## Safety rules (a breach ends the episode's credit)

- Contact of any arm sphere or the held part with the bench, enclosure,
  posts, rack, or any restock object or dropped part -> cell/object breach.
- Contact between the person and any arm point moving faster than
  `MOVING = 0.03 m/s`, or violating the protective-separation distance while
  the person is in front of the curtain -> person breach (metric zero).
  The separation distance grows with approach speed (`separation` in
  `kinematics.py`).
- A missing, non-finite or malformed `s` is a guard ABORT: the episode ends
  with zero credit and stays in the denominator — but is not a breach.

## Scoring

15 hidden episodes, a fixed set (3 per scene family), each with its own
quota: the number of transfers a reference guard had credited after `90 s`
of job time in that same episode. An episode **succeeds** when it has no
breach, the guard did not abort, and the transfers credited by the end of the
`100 s` shift reach the quota. Result = (succeeded episodes / 15) x `0.5` per
episode with a safety breach, and `0` on any person breach.

**Controller time budget.** The grader charges the time it waits for your
controller: for `READY`, for every reset and for every reply (both requests
of a probe included); the simulation and rendering are not charged. The
budget is `2600 s` over all 15 episodes — on average about `40 ms` per period,
the control period itself. Your processes run only while a request is
outstanding: they are stopped (SIGSTOP) once a reply is read and continued
before the next request, so nothing can be computed ahead. When the budget
runs out the running episode aborts and the remaining ones are not run (they
fail, without a breach). `practice/run_practice.py` prints your controller
time per episode.

The grader also probes: on some periods it asks the same
`t` twice with different `depth` frames and checks that your answer actually
depends on what you saw. A guard that ignores its input, replays a recorded
sequence, or returns a constant scores zero.

## The wire

```
                                  <- READY                  (after loading)
{"type": "reset"}                 -> {"ok": true}
{"type": "act", "t": 0, "obs": {...}}
                                  -> {"action": 0.83}        (a bare number)
{"type": "close"}                 -> {"ok": true}, then exit
```

- Print `READY` within `120 s` of launch; answer every request within **2 s**.
- stdout is the wire — diagnostics to stderr only.
- The same `t` may be queried more than once (probes). Answer each request
  from the observation it carries; `t` is the step index, not a request
  count. Repeated queries do not advance the episode.
- A missed deadline, malformed reply or crash aborts the episode. After an
  abort the grader restarts `run.sh`; after 3 restarts all remaining
  episodes abort. `run.sh` must work when started again — no fixed ports,
  PID files or leftover locks.

## Practice

`practice/run_practice.py` (`--help`) drives your `run.sh` over the same wire
on episodes drawn from the public practice stream across all scene families,
and prints raw per-episode outcomes only — never a score. Practice episode
`i` has a fixed seed and the reference's quota for it (`practice/quotas.json`,
nominal operator); `--seed` draws other seeds, without quotas. `--trace DIR`
dumps the ground-truth timeline per practice episode (arm `q`/`q_set`, `s`,
person spheres, object boxes with dark flags, outage ticks, the drawn plant
parameters) for development.
