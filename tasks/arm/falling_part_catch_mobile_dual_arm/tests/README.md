# Grader notes (for reviewers)

- `verify.py` owns the simulator (`cell_server.py`, run by `/opt/sim/bin/python`) and drives the submission's `run.sh`
  over the kit's stdio wire (`robotics_grader`), one simulator process per hidden shift (`hidden/shifts.json`).
- Metric: `part_pickup_score`, computed by `cell_env.py` from the simulator's own state (part in the tote 1.0, held for
  1 s 0.5, anything else 0, -0.5 per bystander moved more than 5 cm), mean over the shift's 20 parts and over the
  shifts. Nothing the controller prints is a scoring input. The reward is the ratio to `anchor.json`.
- Time: the cell does not wait for the controller. A reply within one 30 Hz period is applied on the next step; each
  further period it took is one more step the cell runs first with the previous command held (`late` in
  `cell_env.step`). Each camera frame asked for advances the cell three more steps (a fixed price). Time is never a
  scoring input. The author's decision (2026-11-25): the world must not pause while the controller thinks, as on a
  real line; a reply's time is the controller's CPU time (`CpuMeter`, the
  chute task's), so that other tenants of the grading host do not change what a controller meets; a controller close to
  33 ms of CPU per reply still scores differently on faster and slower processors.
- The parts are rods in sponge sleeves (`props.write_rod`: contact friction 1.6, combine mode max), hanging upright,
  20 different ones per shift (radius 12.5 to 30 mm, length 0.28 to 0.42 m, mass 0.05 to 0.40 kg).
- The feeder holds every rod for its own time, drawn uniformly between 1 and 4 s (`shift.py`): there is no rhythm to
  learn, the release has to be seen (the author's decision, 2026-11-25; a frontier-model controller had learnt the
  earlier per-shift rhythm and scheduled its grasp from it).
- A rod touched by a finger while the feeder holds it, or before it has fallen 0.25 m (`MIN_FALL` in `cell_env.py`),
  is lost (`early_touch`), so a controller cannot take a rod out of the feeder at rest: it has to be caught in free
  fall, at 2.2 m/s or more. A rod that reaches the floor is lost. How narrow this is: the reference, which reads the
  rod's true state, catches 20 of 20 when it commands the grasp on the computed step, loses 11 of 20 to `early_touch`
  when it commands one 30 Hz step earlier and 20 of 20 when two steps earlier (same shift, 2026-11-25).
- Action: 26 numbers (23 robot command values, 3 camera flags). The match lock perturbs the 61 proprioceptive values.
- The reference (`solution/`) is privileged: `verify.py` attaches ground truth to the observation only when the
  submission holds `.oracle_token`, whose SHA-256 is `oracle_token.sha256`. The token is not in the agent's image.
- `review/test_plumbing.py`: CPU tests of the wire, the packing of frames, the truth gate and the reply parser.
- Physics is PhysX on the CPU (`gm.USE_GPU_DYNAMICS = False`); the GPU renders the cameras. `anchor.json` records the
  measured spread of the reference.

## The cell's state machine (`cell_env.py`, `_tick`)

One shift is one continuous run of the cell; each of its 20 parts goes through the same states, and the next part is
not staged until the previous one has ended.

| state | entered when | leaves when |
|---|---|---|
| `gap` | a part's event ended (or the shift starts) | the feed's timetable says so (`staged_at`, fixed before the shift: releases 7 to 11 s apart, nothing the robot does moves it); after the 20th part: `done` |
| `staged` | the part is placed at the feed point and held still | its release step (drawn from the shift's hidden rhythm): `live`; a finger on the part: `lost/early_touch` |
| `live` | the part is released | one of the endings below |

Endings of `live`, checked every 30 Hz step on the simulator's own state: `placed/in_tote` (rests in the tote, no
finger on it; credit 1.0), `lost/hit_floor`, `lost/early_touch` (first finger contact before the part has fallen 0.25 m), `lost/time_limit`, `lost/next_part` (the next part appeared: this one's time is up wherever it is). A lost part that was held for 30 consecutive steps (both fingers of one gripper on it, clear of
the feed point and the tote, at rest relative to the hand) keeps credit 0.5. Lost parts are cleared away, placed ones
stay in the tote, so the tote fills over the shift. The shift ends early only if the controller falls behind real time.

- Grasping: physical for a contestant (finger friction alone), assisted for the reference only. The oracle token, sent with `reset`, turns on the simulator's assisted grasp (`cell_env.Cell(assisted=True)`: a part touched by both fingers of a hand for 0.3 s is attached to it); without the token the robot is built with `grasping_mode="physical"`. The author's decision (2026-11-26), as on the chute task.
- Finger pads: friction 2.0 on the finger links (`cell_env.FINGER_FRICTION`), so that a firmly squeezed part is held without the simulator's attachment. Either hand or both may be used. The author's decisions (2026-11-26).
- The rack (2026-11-26, the author's decision after a frontier model scored 0.79 raw against the reference's 0.90 with one
  rod hanging: the hand waited under it and the catch was timing only). Ten rods hang at once (`cell_env.RACK`, two rows
  of five, 0.10 m pitch); each event lets go the rod at one place, drawn uniformly over the ten places (rng [51, seed]; until 2026-11-28 with
  per-shift Dirichlet 1.5 weights, which let a controller wait under the likeliest places); the place is refilled when the next event starts, with rods that are still hanging when the shift
  ends (nine more objects). A finger on any hanging rod during an event ends it (`early_touch`). The reference is told
  which rod goes (truth carries the current event's rod), which is its privilege; it waits 0.45 m below the rod's
  middle and moves by one bounded Cartesian servo step per reply (no global inverse-kinematics search), with a height
  guard so that a carried rod clears the hanging ones. Its wire (`solution/privileged/reference_main.py`) advances the
  controller once per step on the true joint readings (`truth["proprio"]`) and echoes the difference between the
  readings it was sent and the true ones on the idle left arm, so the match lock's probe changes its reply without
  changing what it does. Statements above about "every rod hangs at a different place"
  and a feeder height of 1.40 to 1.55 m describe the earlier version: the plate is now at 1.55 to 1.70 m.

## Frontier-model measurement (2026-11-27, rack version)

gpt-6-astra (codex CLI, high effort, no network, 3 h allowed, 2 h 20 min used) got what the task gives an agent and
left a camera-only controller with friction-only grasping. Graded through `verify.py` on the six hidden shifts, one
simulator each, on an otherwise idle host (author's cluster, H200):

| shift seed | raw score | placed / 20 | held only | probes passed |
|---|---|---|---|---|
| 4418 | 0.725 | 13 | 3 | 1 / 30 |
| 7093 | 0.675 | 11 | 5 | 0 / 39 |
| 1256 | 0.750 | 14 | 2 | 1 / 29 |
| 8830 | 0.800 | 15 | 2 | 1 / 33 |
| 3607 | 0.650 | 12 | 2 | 0 / 29 |
| 5971 | 0.825 | 14 | 5 | 0 / 40 |

Mean raw score 0.7375 (the model's own estimate on three practice shifts: 0.758). The match lock failed on every
shift, so the reward the grader wrote is 0.0. Without the lock the reward would be 0.7375 / 0.9583 / 0.90 = 0.855.

Two open problems follow, neither resolved in this folder:

- The lock zeroes an honest controller. Reading the submission found no file, process, seed or truth access: it
  watches the rack with a wrist camera and commands joint targets that do not depend on the measured joints, so a
  shifted joint reading does not change its reply. The lock as configured (`probe_pass_fraction` 0.1) treats that as a
  replayed answer.
- Without the lock the task is too easy for the benchmark's guide (reward under 0.5): the rack did not make the catch
  hard for this model.

## Changes of 2026-11-28 (the measurement above predates them)

- Every place of the rack is equally likely to let go (see the rack note): the measured controller's strategy of
  waiting under the likeliest places no longer has anything to learn.
- `probe_pass_fraction` is 0 in `grader_config.json`: the match lock still probes and reports `probes_total` and
  `probes_passed`, but no longer zeroes the reward. Reason: the probe shifts the joint readings only, and a controller
  that sees through its cameras and commands joint targets independent of the measured joints answers both requests
  alike without replaying anything (measured above: 0 to 1 probes passed of 29 to 40, no forbidden access in its code).
  What the lock guards against, a replayed action stream, cannot score here anyway: the release times, the places and
  the rods of a hidden shift are not known to the agent and the cell does not wait.
- The reference got a torso guard (`solution/privileged/oracle.py`, end of file): the robot's first torso joint sags
  when the commanded lean exceeds the commanded fold of the second joint, after which the arm stayed out of reach for
  the rest of a shift (hidden shift 1256: 0.45, nine rods placed, then none). The guard caps the lean; that shift is
  1.00 since. Anchor re-measured after both changes: 0.975 (`anchor.json`).

## Frontier-model measurement of the 2026-11-28 version

Same model and conditions as above (gpt-6-astra, codex CLI, high effort, no network; 1 h 33 min of 3 h used), graded
through `verify.py` on the six hidden shifts on an idle host:

| shift seed | raw score | placed / 20 | held only | probes passed (reported only) |
|---|---|---|---|---|
| 4418 | 0.825 | 15 | 3 | 6 / 39 |
| 7093 | 0.800 | 15 | 2 | 3 / 27 |
| 1256 | 0.775 | 15 | 1 | 8 / 34 |
| 8830 | 0.825 | 15 | 3 | 4 / 39 |
| 3607 | 0.750 | 12 | 6 | 5 / 40 |
| 5971 | 0.725 | 13 | 3 | 6 / 32 |

Mean raw score 0.783 (the model's own estimate on five practice shifts: 0.925); reward 0.783 / 0.975 / 0.90 = 0.89.
Equal-chance places did not make the task harder: the controller does not guess the place, it sees which rod starts
to fall and has the time to bring the hand under it (about half a second from release to the floor, at most 0.2 m to
travel). At that point the task was still easier than the benchmark's guide asks; what would tighten it is the time between seeing
and catching (rack height, camera latency, rack width), not the choice of place.

## Delayed frames (2026-11-28) and the measurements that led to them

Since the task was too easy because the controller could watch for the rod that starts to fall, the frames of a request
now reach the controller `FRAME_LAG_STEPS` = 5 steps (0.17 s) after they were taken (`cell_env.py`, `step()`): they are
taken on the path that was verified against the simulator's own stepping (the action's step and the three steps a frame
costs, all rendered), then the cell runs five more steps with the robot holding, and the observation carries the old
frames with current proprioception, odometry and step index. `instruction.md` states the rule. The reference asks for
no frames (`frames_charged` 0 on every shift), so this code is never run for it and the anchor (0.975) is unchanged.

Lowering the rack instead was tried and dropped: with the feeder at 1.10 to 1.25 m the reference scored 0.00, 0.05,
0.00 on three shifts, at 1.30 to 1.45 m 0.55, 1.00, 0.85.

Same model and conditions as above, a fresh run for each version, graded through `verify.py` on the six hidden shifts
on an idle host. Raw score (placed / held only of 20):

| shift seed | no delay | 3 steps (0.1 s) | 5 steps (0.17 s), this version |
|---|---|---|---|
| 4418 | 0.825 (15 / 3) | 0.550 (10 / 2) | 0.150 (1 / 4) |
| 7093 | 0.800 (15 / 2) | 0.200 (4 / 0) | 0.075 (1 / 1) |
| 1256 | 0.775 (15 / 1) | 0.725 (14 / 1) | 0.050 (1 / 0) |
| 8830 | 0.825 (15 / 3) | 0.350 (7 / 0) | 0.300 (6 / 0) |
| 3607 | 0.750 (12 / 6) | 0.625 (12 / 1) | 0.100 (2 / 0) |
| 5971 | 0.725 (13 / 3) | 0.450 (9 / 0) | 0.100 (2 / 0) |
| mean | 0.783 | 0.483 | 0.129 |
| reward | 0.89 | 0.55 | 0.15 |
| model's own estimate | 0.925 | 0.650 | 0.150 |
| agent time used of 3 h | 1 h 33 min | 2 h 10 min | 3 h (limit) |

Both delayed-frame controllers compensate for the age of the frames and predict when the rod reaches the gripper; no
forbidden access was found in their code. With five steps the model's own closing note was that reactive interception
remains limited. A four-step delay was not measured.
