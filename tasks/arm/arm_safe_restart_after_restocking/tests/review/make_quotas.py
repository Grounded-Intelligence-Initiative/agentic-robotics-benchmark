"""Measure an episode's quota: the reference guard (solution/) driven over the wire
exactly as the grader drives a submission, on the episode's fixed scene and seed; the
quota is the number of transfers it had credited by restartsim.QUOTA_AT_S of job time.

    python make_quotas.py hidden <i> <ref_submission_dir>    -> quota_hidden_<i>.json
    python make_quotas.py practice <i> <ref_submission_dir>  -> quota_practice_<i>.json
    python make_quotas.py merge <n_hidden> <n_practice>      -> scenes/hidden.json episodes,
                                                                practice/quotas.json

Hidden scenes come from hidden_<i>.json (gen_hidden.py); practice scenes are drawn the
way run_practice.py draws them, with the nominal operator.
"""

import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
TASK = os.path.dirname(HERE)
sys.path.insert(0, TASK)
sys.path.insert(0, HERE)
import numpy as np  # noqa: E402
import restartsim as rs  # noqa: E402
import verify  # noqa: E402
from proxy_batch import LocalSolver  # noqa: E402
from robotics_grader import ProbeLock  # noqa: E402

PRACTICE = os.path.join(TASK, "..", "environment", "setup", "payload", "practice")


def practice_scene(i):
    sys.path.insert(0, PRACTICE)
    import importlib.util
    spec = importlib.util.spec_from_file_location("run_practice", os.path.join(PRACTICE, "run_practice.py"))
    rp = importlib.util.module_from_spec(spec)
    sys.modules.setdefault("restartsim", rs)
    spec.loader.exec_module(rp)
    return rp.draw_scene(i), rp.practice_seed(i)


def measure(kind, i, sub):
    cfg = json.load(open(os.path.join(TASK, "grader_config.json")))
    if kind == "hidden":
        scene = json.load(open(os.path.join(HERE, "hidden_{}.json".format(i))))
        seed = verify.episode_seed(cfg["scene_salt"], i)
    else:
        scene, seed = practice_scene(i)
    lock = ProbeLock(np.random.default_rng(1000 + i), rate=cfg.get("probe_rate", 0.05),
                     pass_fraction=cfg.get("probe_pass_fraction", 0.25))
    solver = LocalSolver(sub, step_timeout=30.0)
    prober = rs.Prober(scene, np.random.default_rng(2000 + i))
    t0 = time.time()
    try:
        solver.reset()
        if kind == "hidden":
            res = verify.run_episode_wire(solver, lock, scene, seed, prober, None)
        else:
            res = rs.run_episode(lambda o: float(solver.act(o["t"], o)), dict(scene), seed)
    finally:
        solver.close()
    dms = np.asarray(res.get("decision_ms") or [0.0])
    row = {"kind": kind, "i": i, "family": scene.get("_family"), "seed": seed,
           "quota": verify.credited_by(res, rs.QUOTA_AT_S),
           "credited_shift": verify.credited_by(res, rs.SHIFT_S),
           "credit_t": res.get("credit_t"), "breach": res.get("breach"),
           "aborted": res.get("aborted"), "steps": res.get("steps"),
           "guard_ms_mean": float(dms.mean()), "guard_s_total": float(dms.sum() / 1000.0),
           "wall_s": time.time() - t0}
    with open(os.path.join(HERE, "quota_{}_{}.json".format(kind, i)), "w") as fh:
        json.dump(row, fh)
    print(json.dumps(row))


def merge(n_hidden, n_practice):
    cfg = json.load(open(os.path.join(TASK, "grader_config.json")))
    scenes, eps = [], []
    for i in range(n_hidden):
        scenes.append(json.load(open(os.path.join(HERE, "hidden_{}.json".format(i)))))
        q = json.load(open(os.path.join(HERE, "quota_hidden_{}.json".format(i))))
        assert not q["breach"] and not q["aborted"], q
        eps.append({"seed": q["seed"], "quota": q["quota"], "family": q["family"]})
    with open(os.path.join(TASK, "scenes", "hidden.json"), "w") as fh:
        json.dump({"salt": cfg["scene_salt"], "scenes": scenes, "episodes": eps}, fh)
    pq = []
    for i in range(n_practice):
        q = json.load(open(os.path.join(HERE, "quota_practice_{}.json".format(i))))
        pq.append({"episode": i, "seed": q["seed"], "quota": q["quota"], "family": q["family"]})
    with open(os.path.join(PRACTICE, "quotas.json"), "w") as fh:
        json.dump({"quota_at_s": rs.QUOTA_AT_S, "episodes": pq}, fh, indent=1)
    print("hidden quotas", [e["quota"] for e in eps], "practice", [e["quota"] for e in pq])


if __name__ == "__main__":
    if sys.argv[1] == "merge":
        merge(int(sys.argv[2]), int(sys.argv[3]))
    else:
        measure(sys.argv[1], int(sys.argv[2]), sys.argv[3])
