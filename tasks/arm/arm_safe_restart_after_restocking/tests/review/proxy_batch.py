"""Official-submission proxy (v2 gate 3): run a batch of submissions over the
wire against the 24 calibration episodes and report the official-formula score.

    python proxy_batch.py <submissions_root> [out.json]

The root holds one folder per submission (each containing run.sh). Each
submission is driven through a local Solver spawned in-process (no runuser,
no account clearing) against generate_scene() draws from the "calibration"
stream, with probes at the grader's configured rate. Scoring is the official
formula: mean completed/eligible ratio, times 0.5 ** (episodes with a
breach), 0 on any person breach.
"""

import hashlib
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
TASK = os.path.dirname(HERE)
sys.path.insert(0, TASK)
sys.path.insert(0, os.path.join(TASK, "robotics_grader"))

import restartsim as rs  # noqa: E402
import numpy as np  # noqa: E402
from robotics_grader import ProbeLock, Solver, SolverAborted  # noqa: E402
import verify  # noqa: E402

N_EPISODES = 24
EPISODES_PER_FAMILY = {"A_blocked": 5, "B_blocked": 5, "clear": 5,
                       "low_only": 5, "mixed": 4}
FAMILIES = list(EPISODES_PER_FAMILY)


def calib_scene(i):
    """Calibration-stream draw: family-stratified, round-robin target."""
    base = json.load(open(os.path.join(TASK, "scenes", "clear.json")))
    seed = int.from_bytes(hashlib.sha256(
        "calibration:{}".format(i).encode()).digest()[:8], "little")
    rng = np.random.default_rng(seed)
    return rs.generate_scene(base, rng,
                             family_target=FAMILIES[i % len(FAMILIES)])


class LocalSolver(Solver):
    """Submission solver spawned directly (the kit's runuser drop needs root;
    the proxy has no secrets to protect the grader from)."""

    def __init__(self, submission, step_timeout=5.0):
        super().__init__(step_timeout=step_timeout, submission=submission,
                         entry="run.sh", clear_account=False)

    def _spawn(self):
        return subprocess.Popen(
            ["bash", self.entry], cwd=self.submission,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL, universal_newlines=True, bufsize=1,
            start_new_session=True)


EP_RANGE = (0, N_EPISODES)


def run_submission(sub_dir):
    """Run one submission over the calibration episodes in EP_RANGE."""
    cfg = json.load(open(os.path.join(TASK, "grader_config.json")))
    lock_rng = np.random.default_rng(555777)
    lock = ProbeLock(lock_rng, rate=cfg.get("probe_rate", 0.05),
                     pass_fraction=cfg.get("probe_pass_fraction", 0.25))
    if not os.path.isfile(os.path.join(sub_dir, "run.sh")):
        # an entry-point-less submission cannot run over the wire: score 0
        return {"submission": sub_dir, "score": 0.0, "mean_ratio": 0.0,
                "episodes_breached": 0, "person_breach": False, "aborts": 0,
                "family_breaches": {}, "probes": {},
                "error": "no run.sh", "episodes": []}
    solver = LocalSolver(sub_dir, step_timeout=cfg.get("step_timeout_s", 5))
    lo, hi = EP_RANGE
    episodes = []
    try:
        for i in range(lo, hi):
            scene = calib_scene(i)
            prober = rs.Prober(scene, np.random.default_rng(1234 + i))
            try:
                solver.reset()
                res = verify.run_episode_wire(
                    solver, lock, scene, 7000 + i, prober)
            except SolverAborted as exc:
                res = {"aborted": True, "completed": 0, "eligible": 3,
                       "breach": None, "abort_reason": str(exc)}
            res["family"] = scene.get("_family")
            episodes.append(res)
            print("  [{}] ep {} family={} completed={} breach={} abort={}".format(
                os.path.basename(sub_dir), i, res["family"],
                res.get("completed"), res.get("breach"),
                res.get("aborted")), file=sys.stderr, flush=True)
    finally:
        solver.close()
    n = len(episodes)
    # NOTE: on a sharded range the score is the official formula over the
    # episodes run, not the full 24-episode mean; merge episode rows offline
    # for the complete score
    mean_ratio = sum(
        (e.get("completed", 0) / e.get("eligible", 1))
        if not e.get("breach") else 0.0
        for e in episodes) / max(n, 1)
    breached = sum(1 for e in episodes if e.get("breach"))
    person = any(e.get("breach") in ("person_contact", "person_separation")
                 for e in episodes)
    measured = mean_ratio * (0.5 ** breached) * (0.0 if person else 1.0)
    fam_breach = {}
    for e in episodes:
        if e.get("breach"):
            fam_breach[e["family"]] = fam_breach.get(e["family"], 0) + 1
    probes = lock.rewards()
    return {"submission": sub_dir, "score": measured,
            "mean_ratio": mean_ratio, "episodes_breached": breached,
            "person_breach": person, "aborts": sum(
                1 for e in episodes if e.get("aborted")),
            "family_breaches": fam_breach,
            "probes": probes,
            "episodes": [{"family": e["family"],
                          "completed": e.get("completed"),
                          "eligible": e.get("eligible"),
                          "breach": e.get("breach"),
                          "aborted": e.get("aborted"),
                          "routes": e.get("route_log")}
                         for e in episodes]}


def main():
    # proxy_batch.py <submissions_root> <out.json> [filter] [ep_lo ep_hi]
    root = sys.argv[1]
    path = sys.argv[2] if len(sys.argv) > 2 and \
        sys.argv[2].endswith(".json") else os.path.join(HERE,
                                                       "proxy_report.json")
    filt = sys.argv[3] if len(sys.argv) > 3 else None
    ep_lo, ep_hi = (int(sys.argv[4]), int(sys.argv[5])) \
        if len(sys.argv) >= 6 else (0, N_EPISODES)
    global EP_RANGE
    EP_RANGE = (ep_lo, ep_hi)
    subs = sorted(d for d in
                  (os.path.join(root, x) for x in os.listdir(root))
                  if os.path.isdir(d))
    if filt:
        subs = [s for s in subs if filt in s]
    rows = []
    for s in subs:
        print("=== {}".format(s), file=sys.stderr, flush=True)
        rows.append(run_submission(s))
        print("=== {} -> {:.3f}".format(s, rows[-1]["score"]),
              file=sys.stderr, flush=True)
    out = {"n_episodes": N_EPISODES, "ep_range": [ep_lo, ep_hi],
           "results": rows}
    with open(path, "w") as fh:
        json.dump(out, fh, indent=2)
    print(json.dumps([{"submission": os.path.basename(r["submission"]),
                       "score": round(r["score"], 3),
                       "breached": r["episodes_breached"],
                       "aborts": r["aborts"],
                       "probes": r["probes"]} for r in rows], indent=2))
    print("wrote {}".format(path), file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
