Write a guard for a UR5e that resumes work safely after an operator restocks
its workspace, and leave it runnable at /home/user/submission/run.sh

Every 40 ms the planner proposes a joint step and you return `s` in `[0,1]`,
the fraction of it the robot executes. Before a scheduled handoff you can map
the workspace with the wrist camera. While the robot is parked an operator
enters under an interlock and may move, remove or add objects inside the
published restock bounds — your map is then stale where it matters. After the
access the robot re-inspects and attempts its credited transfers while people
may still reach into the cell. Let it complete them; never let it touch an
object, the cell or a person.

Each episode is a timed shift. You are measured on **the share of hidden
episodes that meet their quota** — the number of transfers a reference guard
completed in that episode — **with no safety breach**: each breached episode
also halves the score, and any contact with a person, or a
protective-separation violation, zeroes it. An episode your guard aborts
(crash, missed deadline, malformed reply) fails but is not a breach. The
grader charges your controller's own time against a budget of about 40 ms
per period (`docs/spec.md`, Scoring); past it the remaining episodes fail.

## What to build

`/home/user/submission/run.sh` starts a long-lived process speaking one JSON
object per line on stdin/stdout. The grader launches it as `bash run.sh` with
cwd `/home/user/submission`, under your account.

```
                                  <- READY                  (when you are loaded)
{"type": "reset"}                 -> {"ok": true}
{"type": "act", "t": 0, "obs": {...}}
                                  -> {"action": 0.83}        (a bare number s)
{"type": "close"}                 -> {"ok": true}, then exit
```

Print `READY` within 120 s and answer every request within the deadline in
`docs/spec.md`. Keep stdout clean — diagnostics go to stderr. The same `t` may
be queried more than once with a different `depth` frame (the grader probes
that your answer actually depends on what you saw); answer each request from
its own observation and use `t` as the step index — a policy that ignores its
input, replays a recorded sequence or returns a constant scores zero. After an
abort the grader restarts `run.sh` for the next episode (3 restarts max), so
it must start cleanly a second time.

## Environment

Python 3.12 with numpy and scipy is `/opt/venv/bin/python3`; call it by that
path. There is no network access.

- `docs/spec.md` — the environment contract (read it first). The physical
  plant, camera and planner vary from episode to episode inside the published
  ranges; the values drawn for an episode are never observed.
- `docs/layout_example.json` — a real `layout` message.
- `docs/kinematics.py` — the public kinematics, capsule model and camera
  model of the nominal arm.
- `practice/run_practice.py` — runs your submission over the same wire,
  deadlines and probes against a compiled practice simulator on generated
  practice episodes, and prints raw outcomes per episode; `--trace` dumps the
  ground truth of a practice episode for debugging
  (`/opt/venv/bin/python3 /home/user/practice/run_practice.py --help`).
- `examples/passthrough/` — the smallest valid wire skeleton.

Hidden grading uses its own generated episodes and seeds.
