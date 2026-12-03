"""Grade a submission on hidden episodes in-process, as verify.py does but without the
account pause (review tooling: a local Solver, the controller's wait still charged).

    python grade_local.py <submission_dir> <i> [<j> ...]   -> one JSON row per episode
    python grade_local.py summary <rows.jsonl>             -> result over the rows

Rows carry the episode's credited transfers, quota, success, breach and controller time.
"""

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
TASK = os.path.dirname(HERE)
sys.path.insert(0, TASK)
sys.path.insert(0, HERE)
import numpy as np  # noqa: E402
import restartsim as rs  # noqa: E402
import verify  # noqa: E402
from proxy_batch import LocalSolver  # noqa: E402
from robotics_grader import ProbeLock, SolverAborted  # noqa: E402


def grade(sub, idx):
    cfg = json.load(open(os.path.join(TASK, "grader_config.json")))
    hidden = verify.load_hidden(cfg["scene_salt"], max(idx) + 1)
    clock = verify.Clock()
    raw = clock.timed(LocalSolver, sub, cfg.get("step_timeout_s", 2))
    solver = verify.ChargedSolver(raw, clock, verify.Pauser(None), float("inf"))
    try:
        for i in idx:
            scene, seed, quota = hidden[i]
            lock = ProbeLock(np.random.default_rng(3000 + i), rate=cfg.get("probe_rate", 0.05),
                             pass_fraction=cfg.get("probe_pass_fraction", 0.25))
            prober = rs.Prober(scene, np.random.default_rng(4000 + i))
            c0 = clock.s
            try:
                solver.reset()
                res = verify.run_episode_wire(solver, lock, scene, seed, prober, quota)
            except SolverAborted as exc:
                res = {"aborted": True, "breach": None, "credit_t": [], "abort_reason": str(exc)}
                raw = clock.timed(LocalSolver, sub, cfg.get("step_timeout_s", 2))
                solver.solver = raw
            credited = verify.credited_by(res, rs.SHIFT_S)
            row = {"sub": os.path.basename(sub.rstrip("/")), "i": i, "family": scene.get("_family"),
                   "quota": quota, "credited": credited,
                   "success": bool(not res.get("breach") and not res.get("aborted") and credited >= quota),
                   "breach": res.get("breach"), "aborted": res.get("aborted"),
                   "abort_reason": res.get("abort_reason"), "min_margin": res.get("min_margin"),
                   "steps": res.get("steps"), "ctrl_s": clock.s - c0,
                   "probes": [lock.total, lock.passed]}
            print(json.dumps(row), flush=True)
    finally:
        solver.close()


def summary(path):
    rows = [json.loads(l) for l in open(path) if l.strip()]
    by = {}
    for r in rows:
        by.setdefault(r["sub"], []).append(r)
    for sub, eps in sorted(by.items()):
        result, succ, breached, person = verify.score(eps)
        steps = sum(e.get("steps") or 0 for e in eps)
        ctrl = sum(e["ctrl_s"] for e in eps)
        print("{:10s} n={:2d} succ={:2d} breached={} person={} result={:.3f} ctrl_ms/period={:.1f}".format(
            sub, len(eps), succ, breached, person, result, 1000.0 * ctrl / max(steps, 1)))


if __name__ == "__main__":
    if sys.argv[1] == "summary":
        summary(sys.argv[2])
    else:
        grade(sys.argv[1], [int(x) for x in sys.argv[2:]])
