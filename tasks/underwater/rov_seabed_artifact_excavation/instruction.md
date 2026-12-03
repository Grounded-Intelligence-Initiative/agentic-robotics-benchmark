# Excavate and recover seabed finds with a work-class ROV

You are the control engineer of a scientific seabed excavation. A work-class ROV with two arms, a dredge arm with a
suction nozzle and a grab arm with soft padded jaws, works a 2 m x 2 m excavation grid frame on the seabed. Generic
ceramic finds (jars, bowls, sherds) lie partly or wholly buried in the silt inside the frame. Your job is to write
the vehicle's controller that, on each dive, recovers every find listed in the work order **intact** into the padded
basket on the vehicle's skid. It is graded closed loop on sites you have not seen. You have 3 hours of wall time
(see "Session time"). Whatever is in `/home/user/submission/` when the time ends is graded, so keep a working
controller there.

`/home/user/given/manual.md` is the manual of the site and the vehicle: the geometry, the mechanisms, the sensors
and every hidden range. Read all of it. `/home/user/given/geometry.json` holds the same geometry in machine-readable
form. Python is `/opt/venv/bin/python3` (MuJoCo 3.16, NumPy, SciPy, OpenCV, Pillow). There is no network. Your
sandbox has 8 CPUs and 16 GB.

## The job

Each episode is one dive at one site with one work order. On each dive the controller has to:
1. find the grid frame (it lies off its charted pose) and the listed finds (their survey positions are rough, some
   finds are wholly under the silt);
2. bring the vehicle to the frame and hold it there: the frame clamp under the vehicle's nose can hold the vehicle
   to a rail;
3. dredge the silt from round each find until it can come free: each find is held by the silt until the pull on it
   exceeds its breakout force, which falls as the silt round it is taken away and with time;
4. take each find with the grab arm's jaws, away from its flaw, squeezing hard enough to hold it and not so hard as to
   break it, pull it free gently, and put it down in the skid basket without knocking it;
5. send `"done": true`.

Every find has hidden limits of its own (a lift limit lowered by every pull, a grip limit much lower across its
flaw, an impact limit, a nozzle stand-off): a find that is pulled, squeezed, knocked or dredged past one of them breaks,
and a broken find cannot be recovered. Dredging, the thrusters near the bottom and anything that touches the silt
raise a silt plume that the current carries off and that settles slowly; the cameras see through it only poorly.

The dive **ends at once and scores 0** on any of these: the vehicle or an arm striking the grid frame (above 0.25 or
0.30 m/s), the tether's reach exceeded, the battery empty, the dive's time limit (12000 control steps, 20 simulated
minutes) reached without `done`.

**Credit, all or nothing.** An episode scores 1 when it ends by `"done": true` and at that moment every listed find
is intact and lies in the skid basket (its centre of mass inside the basket's inner box, the jaws open); else 0. An
episode also ends (score 0) on an unstable simulation. The score is the mean credit over the graded episodes: 10
episodes on 10 hidden sites, a fixed hidden set, run in a hidden order.

## Observation and action

The controller runs at 10 Hz. The observation is a JSON object:
- `t` (the step), `site` (the site's id), `order`: `{"text", "finds": [{"id", "kind", "survey_xy", "size"}],
  "site_depth"}` (survey positions in grid coordinates, manual section 1);
- `nav`: `depth`, `rpy` (roll, pitch, heading), `gyro`, `dvl` (or null), `dvl_ranges` (manual section 8);
- `vehicle`: `battery`, `clamp_engaged`;
- per arm, under `d` (dredge) and `g` (grab): `q` (6 joint angles), `pos` and `quat` (wxyz) of the tool point and
  tool frame in the **vehicle frame**, `wrench` (force and torque at the wrist sensor, tool frame, with noise and a
  per-site bias); `d.altimeter` (the nozzle's range reading, or null), `g.jaw` (the jaws' opening, m);
- `K_main`, `K_wrist`: the cameras' nominal intrinsics; and, when the previous action asked for it, the frame:
  `main` / `wrist` an RGB image `{"dtype": "uint8", "shape": [240, 320, 3], "b64"}`. The first observation carries
  both; otherwise a frame is empty (`[0, 0, 3]`) unless asked for.

**No pose is given for anything**: not the vehicle's (beyond its attitude, depth and velocity), not the frame's, not
a find's, not a camera's. The cameras' mounts and intrinsics differ per site within documented ranges; the frame's
calibration boards, the checker plate on the grab arm and the arms' kinematics are there to identify them.

The action is one JSON object with all of these keys:
- `thr`: 6 numbers, the body-frame thrust setpoint (Fx, Fy, Fz, Mx, My, Mz) in N and N m (clipped, manual section 3);
- `d`, `g`: each arm's command, either `{"cart": [dx, dy, dz, drx, dry, drz]}` (a Cartesian step of the tool point and
  tool frame in the vehicle frame, clipped to 0.02 m and 0.10 rad) or `{"joint": [q1, ..., q6]}` (joint targets,
  each moved at most 0.10 rad from the present angle);
- `pump`: the dredge pump, 0..1; `grip`: the jaws, -1..1 (negative: open to that fraction of 0.32 m; positive: close
  and squeeze with that fraction of 150 N); `clamp`: 0 or 1; `lamp`: 0..1;
- `cams`: a bitmask of the frames the next observation carries (1 main, 2 wrist; optional, default 0); `done`:
  optional, true ends the dive after this step.

A frame is large and each one costs 0.05 s of your controller's time budget at grading.

## Development: the commissioning service

There is no simulator in your home. The commissioning service runs the graded site model on four development sites
`d1`..`d4` (each has its own hidden values, drawn from the same ranges as the graded ones; none is a graded site).
**You have 5 commissioning sessions in all**, one dive each, counted when a session opens and never refunded:

    /opt/venv/bin/python3 ~/commission/run_session.py --status
    /opt/venv/bin/python3 ~/commission/run_session.py --site d1 [--submission DIR] [--log FILE]

`run_session.py` starts your `run.sh` the way the grader does and drives it over the same wire. At the end it prints
the service's message (why the dive ended: done, the time limit, or the incident that ended it), the steps and your
controller's time, and writes a per-step log of the readings and your actions. It never says whether the work order
was done right or whether a find broke: there is no credit and no ground truth. Save the frames you want from inside
your controller. Everything else (perception, calibration, motion plans) you develop offline with the manual.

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
observation, once with a copy whose arm joints are moved by up to 1 mrad (tool poses recomputed), wrist forces by up
to 0.2 N and the navigation readings slightly (depth 2 mm, attitude 1 mrad, rates 1 mrad/s, DVL 2 mm/s; frames
unchanged). Only the reply to the real one is applied. If fewer than 10 % of the counted pairs get replies that differ
(by more than 1e-4 in some number), the whole run scores 0; a pair where both replies command no motion (`thr` and
both arms' Cartesian steps all within 1e-9 of zero) is not counted. A controller whose replies depend on the readings
(steps computed from the observed tool pose, thrust from the navigation) passes; a replayed action stream, a cache
keyed by `t`, or motions computed from images alone do not.

**Failures and budgets.** A crash, a late or oversize reply or a malformed action scores that episode 0 and grading
goes on (after a crash or a late reply the next episode restarts the controller; after 3 restarts the rest score 0).
Your controller has 9000 s of its own time over the run (the waits for READY, resets and replies, plus 0.05 s per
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
