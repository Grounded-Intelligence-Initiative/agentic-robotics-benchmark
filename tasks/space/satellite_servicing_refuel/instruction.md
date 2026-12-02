# Capture, berth and refuel a tumbling client satellite

You are the control engineer of an on-orbit servicing mission. A free-floating servicer with thrusters and a 7-joint
arm (a gripper, a cap driver with a heater and a fill nozzle, changed at a caddy on the servicer) must capture a
client satellite that tumbles and drifts, berth it, open the blanket flap over its fill valve, remove the valve's
two caps, run the transfer and re-cap both. Your job is to write the servicer's controller. It is graded closed loop
on clients you have not seen. You have 3 hours of wall time (see "Session time"). Whatever is in
`/home/user/submission/` when the time ends is graded, so keep a working controller there.

`/home/user/given/manual.md` is the manual of the servicer and the client: the geometry, the mechanisms, the sensors
and every hidden range. Read all of it. `/home/user/given/geometry.json` holds the same geometry in machine-readable
form. Python is `/opt/venv/bin/python3` (MuJoCo 3.16, NumPy, SciPy, OpenCV, Pillow). There is no network. Your
sandbox has 8 CPUs and 16 GB.

## The job

Each episode is one servicing job on one client. The controller has to:
1. find the client and estimate its pose, tumble and drift from the servicer's own cameras (nothing reports the
   client's state);
2. bring the servicer to a station near the client and grapple the adapter ring with the gripper while matching the
   ring's motion; the ring tears off above a hidden load;
3. detumble the stack without overloading the ring, and berth the client;
4. peel the blanket flap open by its tab without tearing it;
5. with the driver, remove the outer cap, then the inner cap; each cap is one of four hidden kinds (manual section 6)
   that need different handling, and a stem twisted past its hidden yield shears;
6. with the nozzle, run the transfer for 30 s with the right preload;
7. with the driver, re-install the inner cap, then the outer cap, each to its stated seat torque;
8. send `"done": true`.

The job **ends at once and scores 0** on an incident: the ring overloaded, a strike (a contact above 300 N), the
flap torn, a stem sheared or a thread stripped, the seal side-loaded, the client lost (more than 12 m away); also at
the time limit (30000 control steps, 50 simulated minutes) without `done`.

**Credit, all or nothing.** An episode scores 1 when it ends by `"done": true` with no incident, both caps
re-installed and seated at no less than 0.9 of their stated torque, and 30 s of transfer done; else 0. An episode
also ends (score 0) on an unstable simulation. The score is the mean credit over the graded episodes: 10 episodes on
10 hidden clients, a fixed hidden set.

## Observation and action

The controller runs at 10 Hz. The observation is a JSON object:
- `t` (the step), `site` (the client's id), `order` (the job's text, the stated seat torques, the transfer time);
- `nav`: the servicer's inertial `pos`, `vel`, attitude `quat` (w x y z) and body `rate`;
- `fuel`; `arm`: `q`, `qd` and `tau` (the 7 joints' angles, rates and drive torques);
- `tool` (`gripper`, `driver` or `nozzle`), `gripper_closed`, `latch` (`grapple`, `berth`, `tab`, `outer`, `inner`,
  `port`: true while held or mated), `tool_temp` (deg C), `transferred_s`;
- `K_navL`, `K_navR`, `K_wristL`, `K_wristR`: the cameras' nominal intrinsics; and, when the previous action asked
  for it, a frame under the camera's name: `{"dtype": "uint8", "shape": [240, 320], "b64"}` (8-bit grey). Otherwise a
  frame is empty (`[0, 0]`); the first observation carries none.

**No pose is given for the client, nor for the tool point**: compute the arm's kinematics from `geometry.json`.

The action is one JSON object with keys:
- `q`: 7 joint targets (rad), the targets at the end of this step; `thrust`: 6 numbers, the servicer's force and
  moment command in the inertial frame (N, N m; manual section 2). Both required.
- optional: `qd` (7 joint-rate feed-forwards), `gains` (`stiff`, `track` (default), `soft`, `limp`), `tau_ff` (7 joint
  torque feed-forwards), `roll_torque` (a number: the wrist roll in torque mode, N m; null or absent: position
  servo), `grip` (`open` / `close`), `engage` and `release` (`outer`, `inner`, `port`), `berth` (bool),
  `tool_change` (`gripper`, `driver`, `nozzle`), `heat` (bool), `cams` (a bitmask of the frames the next observation
  carries: 1 navL, 2 navR, 4 wristL, 8 wristR; default 0), `done` (true ends the job after this step).

A frame is large and each one costs 0.1 s of your controller's time budget at grading.

## Development: the commissioning service

There is no simulator in your home. The commissioning service runs the graded servicing model on four development
clients `d1`..`d4` (each has its own hidden values, drawn from the same ranges as the graded ones; none is a graded
client). **You have 5 commissioning sessions in all**, one job each, counted when a session opens and never
refunded:

    /opt/venv/bin/python3 ~/commission/run_session.py --status
    /opt/venv/bin/python3 ~/commission/run_session.py --site d1 [--submission DIR] [--log FILE]

`run_session.py` starts your `run.sh` the way the grader does and drives it over the same wire. At the end it prints
the service's message (why the job ended: done, the time limit, or the incident that ended it), the steps and your
controller's time, and writes a per-step log of the readings and your actions. It never says whether the job was
done right or how close anything came to a limit: there is no credit and no ground truth. Save the frames you want
from inside your controller. Everything else (perception, motion plans, cap handling) you develop offline with the
manual.

## Deliverable and grading

Put your controller in `/home/user/submission/` with a `run.sh`. Only that folder exists at grading (a separate
sandbox): copy into it everything your controller needs. At most 5000 files and 200 MiB, a real folder.

**The wire.** The grader starts `bash run.sh` in that folder, as your user, with only local (AF_UNIX) sockets and with
only `PATH`, `HOME`, `LANG` and the numerics variables set. One JSON object per line on stdin/stdout:
- the controller prints `READY` within 120 s of starting;
- `{"type": "reset"}` -> `{"ok": true}`: an episode starts;
- `{"type": "act", "t": t, "obs": {...}}` -> `{"action": {...}}`, within 30 s, one line of at most 4 MiB;
- `{"type": "close"}` -> `{"ok": true}`, then exit.

Stdout carries only these messages; log to stderr. `~/helpers/wire_skeleton.py` is optional boilerplate.

**Repeated steps.** About 1 % of steps are asked twice with the same `t`, in a hidden order: once with the real
observation, once with a copy whose joint angles are moved by up to 1 mrad, joint rates by up to 1 mrad/s, joint
torques by up to 0.05 N m, the servicer's position by up to 2 mm, velocity by up to 1 mm/s, attitude by up to
0.5 mrad, body rates by up to 0.5 mrad/s and the tool temperature by up to 0.3 deg (frames unchanged). Only the reply
to the real one is applied. If fewer than 10 % of the pairs get replies that differ (by more than 1e-4 in some
number), the whole run scores 0. A controller whose replies depend on its readings (joint targets from the measured
joints, thrust from the navigation) passes; a replayed action stream, a cache keyed by `t`, or motions computed from
images alone do not.

**Failures and budgets.** A crash, a late or oversize reply or a malformed action scores that episode 0 and grading
goes on (after a crash or a late reply the next episode restarts the controller; after 3 restarts the rest score 0).
Your controller has 9000 s of its own time over the run (the waits for READY, resets and replies, plus 0.1 s per
frame asked for); when it runs out, the rest score 0. The simulation's own time is not counted. Your controller runs
as one process for the whole run. It cannot open internet sockets; leftover processes the grader cannot stop score
the run 0.

**Numerics.** Every `/opt/venv` Python computes the same here and at grading: the image pins NumPy's BLAS kernels
and threads (`OPENBLAS_CORETYPE=Haswell`, `OPENBLAS_L2_SIZE=256`, `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`,
`NPY_DISABLE_CPU_FEATURES`, `OPENCV_IPP=avx2`). Do not change them.

## Session time

This session is stopped 3 hours of wall time after it started; `bash /home/user/session_time.sh` prints the
minutes used and left. Run it when you begin and before decisions that depend on the time left. Keep a complete,
runnable submission in place from early on.
