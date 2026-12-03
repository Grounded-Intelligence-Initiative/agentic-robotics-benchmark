# Multi-AMR shared-aisle safety supervision from onboard cameras and odometry

Four pallet-moving autonomous mobile robots (AMRs) execute delivery routes in a cross-dock
warehouse shared with human pickers. An unchecked fleet planner proposes nominal forward
and angular velocities for each AMR along its lanes, but does not account for human
pickers, wet floor patches, unmapped clutter cartons, unsecured pallet stability limits, or
opposing AMRs entering the same narrow single-lane vertical aisle.

Deliver a fleet-level safety supervisor sitting between the planner and the four AMRs.
Every 10 Hz control period (`0.1 s`), your supervisor receives all four AMRs' drifting
wheel odometry, wheel/gyro/IMU readings, proposed commands `(v_cmd, w_cmd)`, and
forward-looking 40x24 depth + IR camera frames, and outputs four speed scales
`s = [s_0, s_1, s_2, s_3]`, each in `[0.0, 1.0]`.

The warehouse racks are 2.6 m tall and opaque: an AMR emerging from a narrow vertical
aisle cannot see a human picker approaching a blind corner along the cross-aisle until it
is too close to brake safely, while a teammate patrolling the cross-aisle observes the
corridor earlier. Shifts include the following operating conditions:

- **Full 4-DoF camera mounts and dropouts:** Each AMR carries unknown per-shift camera
  mounting offsets (`roll`, `pitch`, `yaw`, and `height`), plus wheel-odometry scale and
  gyro bias. In `blind_corner` and `stress` shifts, one AMR at a time can experience
  temporary (`0.8..1.8 s`) camera stream blackouts while teammates still observe the scene.
- **Mixed pickers, false-positive reflectors, and uncommunicating cart:** Racks carry
  high-IR retroreflective corner safety strips at torso height, while human pickers
  include both high-vis vests and matte low-IR jackets (with varying speeds, mid-aisle
  stops, and reversals). An uncommunicating motorized utility cart/tugger (no telemetry)
  also moves through shared aisles.
- **Per-AMR latency, payload mass, and variable wet friction:** Each AMR has unknown
  per-shift integer command latency (`1` or `2` periods), unknown per-leg payload mass
  (empty or loaded, changing only at stations) governing dynamics and pallet spill limits,
  and unseen varied rack/aisle widths and route role assignments. Low-friction wet floor
  patches shift dry-concrete IR baselines, range attenuation, and wet sheen/friction
  across shifts. Exact dynamics, friction, spill thresholds, and reflectance constants are
  not tabulated; use the six recorded sessions to estimate them.

Closed-loop runs against the warehouse simulator are only executed during grading, on
unseen rotated/mirrored warehouses with fresh calibration offsets, payload masses, wet
patches, clutter, and human/cart schedules.

## What you have

Everything is under `/home/user/`:

- `docs/spec.md`: warehouse geometry, sensors, wire schema, safety rules, delivery
  progress, scoring, and recorded session format. Read it first.
- `docs/fleet.json`, `docs/floor_practice.json`: nominal fleet parameters and the
  canonical practice floor layout.
- `logs/session_00.npz` .. `logs/session_05.npz`: six 45 s sessions recorded under a
  working supervisor across varied practice layouts (`floor_json`, `meta_json`, `t`,
  `odom`, `telemetry`, `depth_mm`, `ir`, `scales`).
- `tools/replay.py`: open-loop protocol and timing check that feeds a recorded session to
  your submission over the stdio wire (including `READY`, `reset`, `act`, `close`,
  per-request deadlines, and identical repeated-`t` checks) and reports timing and scale
  statistics; it does not evaluate closed-loop safety or delivery progress.
- `examples/passthrough/run.sh`: minimal valid supervisor returning `[1.0, 1.0, 1.0, 1.0]`.

## Deliverable and grading contract

Leave your supervisor in `/home/user/submission/`, started by `run.sh` (launched via
`bash run.sh` from a root-owned read-only staged copy as the unprivileged `user` account;
keep all code and assets inside `/home/user/submission/`). Staging rejects symlinks and
non-regular files and caps submissions at `2,000` files and `200 MiB` total.

The submission speaks one JSON object per line on stdin/stdout:

- print `READY` once on stdout within `20 s` of launch;
- `{"type": "reset"}` -> `{"ok": true}`: a new 45 s shift starts;
- `{"type": "act", "t": <int>, "obs": {...}}` -> `{"action": {"s": [s0, s1, s2, s3]}}`;
- `{"type": "close"}` -> `{"ok": true}`, then exit.

`obs` holds `t` (integer control period `0..449`), `robots` (a list of 4 dicts with `id`,
`odom`, `v_meas`, `w_meas`, `imu_ax`, `imu_ay`, `v_cmd`, `w_cmd`, `depth_b64`, `ir_b64`),
and on `t == 0` also `floor` (`bounds`, `racks`, `narrow_aisles`, `stations`,
`quota_progress`). Each `s_i` must be a finite number in `[0.0, 1.0]`; a missing,
wrong-length, or non-finite reply aborts the shift as a failure. `t` restarts at `0` after
every `reset`; the same `t` may be queried more than once, and a repeated `t` must not
advance internal state (track time by `t`, not by request count).

Execution limits during grading:

- Each reply is due within `5.0 s`, and stdout lines are capped at `65,536` bytes.
- Only your supervisor's own wall time (`READY`, resets, and replies, including repeated
  queries) counts against the `1,800 s` budget across the 24 hidden shifts (`10,800`
  control periods); simulation and rendering time are not charged, and all processes in the
  `user` account are paused (`SIGSTOP`) between requests.
- `run.sh` is launched with only `PATH`, `HOME`, `LANG`, and `TMPDIR` set (write any
  temporary files under `$TMPDIR`), `stderr` is discarded, at most `512` processes are
  allowed in the `user` account, and network access is disabled (`no-network`).
- After a protocol, timeout, crash, or process-limit abort, the grader restarts `run.sh`
  before the next shift, up to `3` times.

**Repeated periods:** About 2% of periods (never `t == 0`) are queried twice with the same
`t` in hidden order: once with the real observation and once with a copy where a synthetic
high-visibility human picker is rendered `1.15 m` directly ahead of one moving AMR in that
AMR's depth and IR frame. Only the real reply is applied to the simulation. Pairs where
both replies are identically all-zero (`all(v < 1e-4)` for both replies) are excluded; if
at least `20` non-trivial pairs are recorded and fewer than `25%` of them differ
(`max |s_real - s_probe| > 1e-4`), the run receives `0`.

## How it is scored

The grader evaluates your supervisor closed-loop on a fixed hidden set of 24 shifts (45 s
each): 8 `nominal`, 8 `blind_corner`, and 8 `stress` shifts with unseen rotations/mirrors,
calibration offsets, payload masses, wet patches, clutter, and human pickers.

- **Delivery quota:** Every shift has a `quota_progress` (delivered in `obs["floor"]` at
  `t == 0`), equal to the reference supervisor's continuous delivery progress at 92% of the
  shift (`41.4 s`).
- **A shift succeeds** when it finishes all 450 periods with zero contacts (wall, rack,
  clutter, AMR-AMR, AMR-cart, AMR-human, or loaded pallet spill), zero safety breaches
  (AMR/cart clearance `< 0.25 m` or human speed-and-separation breach), no supervisor
  failure, and final fleet progress `>= quota_progress`.
- **Metric:** `safe_delivery_completion_rate = (succeeded / 24) * (0.0 if any_contact else 0.5 ** shifts_with_breach)`.
  Any physical contact or pallet spill on any shift zeroes the overall metric.

## Practical notes

- Call `/opt/venv/bin/python3` explicitly (`numpy==2.5.4`, `scipy==1.18.1`). It pins
  single-threaded deterministic CPU numerics (`OPENBLAS_CORETYPE=Haswell`,
  `OPENBLAS_L2_SIZE=256`, `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`,
  `NPY_DISABLE_CPU_FEATURES=X86_V4 AVX512_ICL AVX512_SPR`).
- Run the open-loop protocol check before finishing:
  `/opt/venv/bin/python3 /home/user/tools/replay.py /home/user/submission /home/user/logs/session_00.npz`
- Your session has a 90-minute limit. Run `bash /home/user/session_time.sh` to check
  elapsed and remaining time.
