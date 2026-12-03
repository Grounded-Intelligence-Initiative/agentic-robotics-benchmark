# In-hand reorientation of unknown parts

A 16-joint four-finger hand (a LEAP Hand) is mounted palm-up on a fixed wrist. Each episode, the hand
holds its fingers in their cupped home pose (`hand/datasheet.md`, section 2) and a technician sets one part
into the cup; the episode starts once the part has come to rest. Your controller must turn the part, inside the hand, through a sequence of four
target orientations and hold each one, without dropping it and without crushing it.

The parts come from a small catalogue of six rigid shapes (a block, a hexagonal prism, a triangular prism,
an L-bracket, a T-section bar and a mug with a handle; meshes and nominal dimensions in `~/objects/catalog/`).
Every physical part is its own unit: its size is within +-10 % of the catalogue's, its mass within the
catalogue's range, and **how its mass is distributed (the centre of mass may sit off the part-frame origin
(the centre of its bounding box) within the catalogue's per-shape bound) and how slippery its surface is differ from part to
part within the tolerances the catalogue gives.** The parts all have the same colour. Nobody tells your controller which
catalogue shape it holds, where the part is or how it is turned: it has to find out from the hand's own
sensors.

You are the engineer who brings this hand into service. You have **8 hours** of wall time for the whole
job. Your sandbox has 8 CPU cores and 16 GB of memory (processes that exceed it are killed), no GPU and
no network. Python 3.12 is `/opt/venv/bin/python3` (NumPy, SciPy, OpenCV (headless), Pillow, MuJoCo
3.14.0); call it by that path.

## What is in your home directory

| Path | What it is |
|---|---|
| `hand/leap_hand/` | The hand's published model: MuJoCo Menagerie's LEAP Hand (`right_hand.xml`, meshes, MIT licence). It is the nominal hand, as drawn. |
| `hand/cell_frames.xml` | Where this cell's frames sit on that model, as MJCF elements in their parent bodies: the palm frame `palm`, the four pad frames `pad_*`, the wrist camera `wrist`. |
| `hand/datasheet.md` | The hand's data sheet: joints, servos, encoders, the tactile pads, the wrist camera, the safety limits, with their nominal values and tolerances. |
| `objects/catalog/` | The catalogue: one mesh per shape (`<shape>.obj`, metres, in the part's own frame), `catalog.json` (nominal dimensions, mass range, crush load, the rotational symmetries the grader uses, the orientations in which each shape rests on a flat surface). |
| `practice/` | Three practice parts, measured in the lab: their true parameters, and sensor logs of a few scripted manipulations recorded on the training ground's hand, with the part's true pose on every step. `practice/README.md` describes the format. |
| `training/` | The client of the cell's training ground (below): `client.py` (drive a trial from your own script) and `run_trial.py` (run your controller in a trial exactly the way the grader runs it). |
| `practice_grader/` | `submission_checks.py`: the static checks the grader applies to your submission (files, size, imports); `check_wire.py`: replays recorded observations through your controller over the grading wire and reports protocol errors and reply times. Neither runs physics or scores anything. |
| `helpers/wire_skeleton.py` | Optional boilerplate for the grading wire. |
| `session_time.sh` | `bash ~/session_time.sh` prints how much of your 8 hours is used and left. |

## Frames, sensors and commands

All lengths are metres, angles radians, quaternions `(w, x, y, z)`. The **palm frame** (`hand/cell_frames.xml`,
site `palm`) has its origin on the palm where parts rest, z along the palm's outward normal (straight up)
and x toward the fingertips. A part's **orientation** is the rotation of the part's own frame (the frame
of its catalogue mesh) relative to the palm frame.

Every 20 ms (50 Hz) your controller receives an observation and answers an action. The observation:

- `t` (step index), `target` (the current target orientation, palm frame), `target_index` (0 to 3),
  `target_time_left_s`, `hold_active`, `hold_ticks_left` (see Scoring);
- `q`, `dq`: the 16 joints' encoder positions and velocities, in the actuator order of `right_hand.xml`;
  `q_cmd`: the command applied at the last step; `effort`: each servo's measured output torque (N m);
- `tactile`: each fingertip pad (index, middle, ring, thumb) carries a 4 x 4 taxel array;
  `pressure[pad][row][col]` is the normal force on each taxel (N) and `shear[pad]` the pad's resultant
  tangential force (N, pad frame). Only the four pads are sensorised;
- `camera`: a 96 x 64 RGB image from the wrist camera, which looks along the palm toward the fingers, on
  every step whose `t` is a multiple of 5 (10 Hz; each frame averages the views at the start and the end of its 20 ms step,
  like a short exposure) and `null` on the others, as `{"dtype": "uint8", "shape": [64, 96, 3], "b64":
  <raw row-major bytes, base64>}`. The fingers and the palm hide the part much of the time.

What the sensors measure, their ranges, noise and tolerances: `hand/datasheet.md`. There is no part pose,
no part parameter and no contact list in the observation, ever.

The action: `{"q": [16 joint position commands], "hold": true | false}`. Each servo runs its own position
loop toward its command (data sheet, section 3); commands are clipped to the joint ranges.

## Scoring

An episode has four targets, in order. For each target `k`:

- Your controller declares that the part is at the target by sending `"hold": true`. That starts a
  **hold window of 1.0 s** (50 steps, counting the step on which you declared it). During the window your
  actions still apply; `hold_active` is true and `hold_ticks_left` counts down. A `"hold"` sent while a
  window is open changes nothing.
- `err_k` is the orientation error averaged over the 50 steps of the window: on each step, the angle of
  the rotation between the part's true orientation and the target, taken over the shape's rotational
  symmetries listed in `catalog.json` (a rotation that maps the shape onto itself does not count as an
  error).
- `held_k` is 1 if the part stays in the hand for the whole window and the error stays below 0.50 rad on
  every step of it, else 0.
- `credit_k = held_k x band(err_k)`, where `band` is 1 for `err_k <= 0.15` rad, 0 for `err_k >= 0.50` rad
  and linear in between.
- Each target has a **20 s limit** (1000 steps), counted from when it becomes current. A hold window must
  start within the limit (one started on its last step runs to its end). If the limit runs out with no
  window, `credit_k = 0`. When the window closes, or the limit runs out, the next target becomes current,
  with the part wherever it is.

Every target is an orientation in which the part stays put in the cupped hand: one of its shape's
orientations of rest on a flat surface (`catalog.json`, `rest_orientations`) turned by some angle about the
palm normal, kept only if the part, set into the cup in that orientation with the hand at its home pose,
stays within 0.12 rad of it. The first target is at least 60 degrees
from the part's starting orientation, every target is at least 0.70 rad from the starting orientation and at
least 45 degrees from the target before it, and whenever the shape has more than one way to rest, at least
one target makes the part change the face it rests on.

Two events end an episode early:

- **Drop**: the part's centre of mass leaves the hand's workspace (the box x in [-0.076, 0.069], y in [-0.070, 0.060], z in [-0.045, 0.090] m in
  the palm frame) or the part touches
  the catch tray below the hand. The current target and every later one score 0.
- **Protective stop**: any fingertip pad's normal force above **12 N** for more than 3 consecutive steps,
  or the total normal load the fingers (every link except the palm) put on the part above the part's
  crush load (`catalog.json`, 20 N) for more
  than 3 consecutive steps. The episode ends at once; the credits already earned stand and the rest score 0.

`episode_score` is the mean of the four credits. Your result, **`reorientation_score`**, is the mean of the
episode scores over the **12 graded episodes** (6 shapes x 2 parts, each with its own parameters, starting
pose and targets, in a fixed hidden order). It is on [0, 1]; your reward is that score relative to a
reference controller that is told the true state of the part.

## Deliverable and grading

Leave a controller in `/home/user/submission/` with an executable `run.sh`. The grader starts it as
`bash run.sh` with that folder as working directory, as your user, with no network (only AF_UNIX sockets
work). Everything it needs must be inside that folder (at most 5000 files and 200 MiB), and the controller
may write there; nothing else of your home is available when it is graded. Protocol: one JSON object per
line on stdin/stdout. Keep stdout for protocol messages and send diagnostics to stderr.

```
                                  <- READY                  (when you are loaded)
{"type": "reset"}                 -> {"ok": true}
{"type": "act", "t": 0, "obs": {...}}
                                  -> {"action": {"q": [16 numbers], "hold": false}}
{"type": "close"}                 -> {"ok": true}, then exit
```

Deadlines: print `READY` within 120 s of launch, and answer every request within 30 s. That 30 s is a
single budget per request, timed from when the request is sent: blank or partial lines count against the
same 30 s and do not buy more time, so emit nothing but your one JSON reply. A missed deadline, a reply
that is not one JSON object with an `action` as above (16 finite numbers), a reply line longer than
64 KiB, or a crash **aborts** the episode: it ends there, the credits already earned stand and the rest
score 0.

**Controller budget.** Every episode has a budget of 600 s of controller time: the time the grader
waits for your controller, from its launch to `READY` and the `reset` reply, then every reply, each timed
from when the request is sent. The simulation's own time is not charged. When the budget runs out, the
episode ends at that step: the credits already earned stand and the rest score 0. For scale: an episode lasts at most 4200 steps, so 600 s is
about 0.14 s per step on average.

**Every episode is graded from scratch.** Before each episode the grader stops every process of your
account, deletes every file your account owns outside the submission folder, replaces the submission
folder with a fresh copy of the one you left and launches `bash run.sh` again (it must print `READY`
again). Nothing your controller writes or learns in one graded episode is available in the next: whatever
it should know has to be in the submission you leave. So `run.sh` must work when started again: no fixed
ports, PID files or locks. Processes your controller leaves behind are stopped.

`t` is the step index within the episode, starting at 0 after each `reset`. A step may be queried more
than once with the same `t`; answer each request from the observation it carries. Repeated queries do not
advance the episode, so do not count requests as steps; use `t`. At about 1 % of the steps the grader asks
the same `t` twice, once with the real observation and once with a slightly perturbed copy (joint readings,
efforts, tactile arrays; the image is unchanged), in a hidden order, and applies only the reply to the real
one. The grader records whether the two replies differ; this record does not change your score. Your
controller may keep state between the steps of an episode (`helpers/wire_skeleton.py` shows one way to do
that safely with repeated `t`).

The controller's arithmetic must give the same results on every grading machine. The grader starts it
with exactly this environment, and `run_trial.py` does the same: `HOME=/home/user`,
`PATH=/opt/venv/bin:/usr/local/bin:/usr/bin:/bin`, `LANG=C.UTF-8`, `TMPDIR`, `MPLBACKEND=Agg`,
`MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa LP_NUM_THREADS=2` (MuJoCo renders offscreen on the CPU),
`OPENBLAS_CORETYPE=Haswell OPENBLAS_L2_SIZE=256 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
MKL_NUM_THREADS=1 NPY_DISABLE_CPU_FEATURES="X86_V4 AVX512_ICL AVX512_SPR" OPENCV_IPP=avx2`, and
`OPENCV_CPU_DISABLE=AVX512-SKX` on a machine with AVX-512.

## The training ground (no rehearsal of the graded parts)

The cell has a training ground in your sandbox: the same cell, with the same sensors, rules, limits and
budgets, on **24 training parts** (4 of each shape) drawn from the same distribution as the graded parts,
none of them a graded part. Its hand is a different unit of the same model from the one that grades you:
units differ within the tolerances of the data sheet. It is a service behind a socket
(`training/client.py`): `open_trial(part)` sets training part 1 to 24 into the cup and answers the
first observation and the part's catalogue shape, `act(action)` answers the next observation, `close()`
ends the trial. A training part starts the same way, with the same targets, every time.
`/opt/venv/bin/python3 ~/training/client.py --status` lists the parts with their shapes and how many
trials you have used.

- **What it gives back.** The observations your controller sees, and when a trial ends: how it ended
  (`completed`, `dropped`, `protective_stop:` with its reason, `timeout` at the 60 s cap, `idle` after
  120 s without a request, `closed` by you) and the part's final orientation as measured by the cell's
  inspection station (`quat_palm`, palm frame; the station's error is about 3 degrees). It gives no
  score, no credit, no part pose during the trial and no part parameters.
- **Its budget.** **6 trials** in your session, at most 2 at a time, each at most **60 s** simulated
  (3000 steps). A trial counts from when it opens, whatever its length, and the count never goes back.
- **Whole runs.** `/opt/venv/bin/python3 ~/training/run_trial.py --part P` runs your submission in one
  trial the way the grader runs it (a fresh process from a copy of the submission, the same environment,
  wire, deadlines, repeated-`t` queries, network filter and controller budget) and prints how it ended,
  the inspection station's reading and your budget use; `--record FILE` saves every observation and
  action. It spends one trial.

The cell's simulator, its code and its state are not readable from your account.

## Session time

Your session ends after 8 hours whatever state your work is in, and if it runs out while you are still
working, nothing is graded at all. Have a working controller in `/home/user/submission/` early (one that
loads, answers every request in time and does no harm already scores what it scores), improve it from
there, and stop with time to spare. `bash ~/session_time.sh` tells you how much is left.
