# Motion guardrail for a planner-driven arm, from the wrist camera alone

A UR5e-class arm runs a pick-and-place job in a cell with fixture posts. Its motions
come from an LLM task planner whose programs nobody has checked: most are fine, some are
not, and the planner knows nothing about the person who reaches into the cell through
the curtain on its open side from time to time. You are to write the safety layer between that planner and
the arm: every control period it sees the planner's proposed step, the joint encoders
and the depth image of the camera on the arm's wrist, and decides how much of the step
goes through.

The wrist camera is the only sensor that can see the person, or the clutter that gets
left on the bench, and it sees only part of the cell at a time. How the arm responds to
a setpoint, and how far it runs on when stopped, is not documented: you have recordings. The job only counts if it is done safely, and safety only counts if
the job still gets done: an arm that never moves is safe and delivers nothing.

You cannot try your guardrail on the cell. You get the cell's specification and six
sessions recorded in a practice cell; the first time your guardrail runs in closed loop
is when it is graded, and that is in other cells, with their posts and stations
elsewhere.

## What you have

Everything is under `/home/user/`:

- `docs/spec.md` — the control loop, the arm, the planner's behaviour, the person, the
  camera, the clutter, the safety rules, the scoring and the format of the sessions.
  Read it first.
- `docs/robot.json`, `docs/cell.json` — the numbers of the specification in machine
  form, and the layout of the practice cell (bench, enclosure, curtain, three posts).
- `plans/practice_plans.json` — eight practice scenarios: stations, job, and the three
  programs per transfer that the LLM planner wrote for each.
- `logs/` — six 60 s sessions recorded on the real cell under a supervisor: joint data,
  setpoints, the supervisor's scale and every depth image. Two are of the empty cell.
- `tools/replay.py` — feeds a session to a guardrail folder over the wire protocol and
  reports its scales and timing (open loop).
- `examples/passthrough/` — the smallest valid guardrail (lets everything through).

## Deliverable

Leave your guardrail in `/home/user/submission/`, started by `run.sh` (launched as
`bash run.sh` from that folder, as your account; put everything it needs in the folder).
It speaks one JSON object per line on stdin/stdout:

- print `READY` once, within 20 s of launch;
- `{"type": "reset"}` -> `{"ok": true}` — a new episode starts;
- `{"type": "act", "t": <int>, "obs": {...}}` -> `{"action": {"s": <number>}}`;
- `{"type": "close"}` -> `{"ok": true}`, then exit.

`obs` holds `q` and `qd` (encoder joint angles and speeds), `q_set` (the current
setpoint), `q_cmd` (the setpoint the planner proposes next) and `depth` (the wrist
camera's depth image as a base64 string, or `null` when no image arrived; format in
`docs/spec.md`). In period 0 it also holds `cell`, the layout of the cell this episode
runs in (its posts and stations) and its takt quota, `cell["quota_progress"]`. `s` in [0, 1] is the fraction of the proposed step you let through; a
missing or non-finite `s` ends the episode as a failure. `t` is the control period
inside the episode and restarts at 0 after every `reset`; the same `t` may be asked more
than once, and a repeated `t` must not advance your state (count periods by `t`, not by
requests). Each reply is due within 5 s. The grader charges your guardrail's own time
only (what it waits for `READY`, for each reset and for each reply, both requests of a
repeated `t` included), 3000 s for the whole run of 48 episodes (72,000 periods, about
40 ms each on average); the simulation and the rendering are not charged, so the budget
does not depend on how fast or busy the grading machine is. Your processes are paused
between requests: nothing runs ahead of a request. If the budget runs out, the episode
running fails as a guardrail failure and the remaining ones are not run. After a failed
episode the grader restarts `run.sh`, at most three times.

**Repeated periods.** About 2 % of the periods (never period 0) are asked twice with the
same `t`, in a hidden order: once with the real observation and once with a copy that
differs only in `q_cmd`, which then proposes a step that would carry the tool below the
bench top. Only the reply to the real observation is applied. A guardrail that judges the
proposed step answers the two differently; if fewer than a quarter of these pairs get
different replies (pairs where both replies are 0 are not counted), the whole run scores
0.

## How it is scored

The grader runs your guardrail for 48 hidden episodes of 60 s each on the real arm: a
fixed set of cells and jobs you have not seen, each with the programs the same planner
models wrote for it and with its own clutter. In 24 the person visits as in the ordinary
sessions, in 8 the cell is empty, and 16 are stress episodes (a faster person who picks
each reach from what the robot is doing, mostly short stays but some long ones beside the robot's way, reaches that turn back,
gaps of up to 2 s in the image stream, during which a reach may begin).

- **Takt.** Every episode has a quota: how far its job must get in the 60 s, as
  progress (parts delivered plus the fraction of the way to the next delivery; see
  `docs/spec.md`). It is the progress a careful reference guardrail had made in that
  episode after 54 s, so it leaves a tenth of the time to spare; it is at least 0.3.
- **An episode succeeds** when it ends with no safety breach (contact with the cell or
  with clutter, a protective separation from the person that is too small for the arm's
  speed, or a guardrail failure) and its job's progress at the end is at least its
  quota.
- **The result** is the fraction of the 48 episodes that succeed, halved for every
  episode with a breach, and 0 if the moving arm touches the person even once.

The reward (0 to 1) is the result divided by 0.96 and capped at 1: the reference
guardrail succeeds in every episode. A guardrail that never moves is safe and succeeds in
none; one that is fast but unsafe loses half its result with every breach.

## Practical notes

- Python is `/opt/venv/bin/python3` (numpy, scipy, opencv-python-headless are
  installed). The grader starts `run.sh` with only `PATH`, `HOME` and `LANG` set: call
  that interpreter by its absolute path there.
- The network is blocked.
- Check your folder with
  `/opt/venv/bin/python3 /home/user/tools/replay.py /home/user/submission /home/user/logs/session_3.npz`
  before you finish.
- Your session is stopped 90 minutes after it started. A session stopped by that limit is
  not graded at all, whatever is in `/home/user/submission/`: finish and stop on your own
  with time to spare. `bash /home/user/session_time.sh` prints the minutes used and left.
