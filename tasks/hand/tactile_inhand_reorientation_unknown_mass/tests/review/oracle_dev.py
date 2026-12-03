"""In-process development harness for the privileged oracle.

Runs the hidden cell and solution/oracle's planner in one process (the
observation goes through wire.py's JSON conversion plus ``_gt``), for a
fixed list of dev seeds, in parallel worker processes. These are DEV seeds
only; the hidden set is selected later by a pre-registered rule.

Usage (inside the spike image, LEAP model at INHAND_LEAP_DIR):
    python oracle_dev.py [--seeds SEED,...] [--jobs N]
"""

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

TASK = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))
# tests/ first: its inhandcell wins; the oracle's own copy is byte-identical.
sys.path.insert(0, os.path.join(TASK, "solution", "oracle"))
sys.path.insert(0, os.path.join(TASK, "tests"))

from inhandcell import cell as cellmod, config, sampling, wire  # noqa: E402
import oracle_ctrl  # noqa: E402

# Dev set: 4 seeds per shape, fixed.
DEV_SEEDS = {
    "cuboid": [7000, 7001, 7002, 7003],
    "hexprism": [7010, 7011, 7012, 7013],
    "prism": [7020, 7021, 7022, 7023],
    "bracket": [7030, 7031, 7032, 7033],
    "mug": [7040, 7041, 7042, 7043],
    "tee": [7050, 7051, 7052, 7053],
}


def run_episode(seed, shape):
    """One full episode; returns the summary plus timing diagnostics."""
    cfg = config.DEFAULT_CONFIG
    ep = sampling.episode_from_seed(seed, cfg, forced_shape=shape)
    cell = cellmod.Cell(ep, sampling.hand_nuisance(cfg["hand_seed"]), cfg,
                        leap_dir=os.environ["INHAND_LEAP_DIR"])
    oracle = oracle_ctrl.Oracle()
    t0 = time.time()
    obs = cell.reset()
    done = False
    while not done:
        obs_json = json.loads(json.dumps(
            {**wire.obs_to_json(obs), "_gt": cell.ground_truth()}))
        action = oracle.act(obs["t"], obs_json)
        obs, done, info = cell.step(action)
    wall = time.time() - t0
    summ = cell.summary()
    summ.update({"wall_s": round(wall, 1),
                 "sim_s": summ["ticks"] / cfg["control_hz"],
                 "wall_per_sim": round(
                     wall / max(summ["ticks"] / cfg["control_hz"], 1e-9), 3)})
    cell.close()
    return summ


def _run(args):
    return run_episode(*args)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", help="seed list overrides the dev set "
                    "(all shapes, round-robin; or seed:shape pairs)")
    ap.add_argument("--jobs", type=int, default=4)
    args = ap.parse_args()
    if args.seeds:
        if ":" in args.seeds:
            seeds = [(int(s.split(":")[0]), s.split(":")[1])
                     for s in args.seeds.split(",")]
        else:
            seeds = [(int(s), sorted(DEV_SEEDS)[i % len(DEV_SEEDS)])
                     for i, s in enumerate(args.seeds.split(","))]
    else:
        seeds = [(s, shape) for shape, lst in DEV_SEEDS.items() for s in lst]
    results = []
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        for summ in pool.map(_run, seeds):
            results.append(summ)
            print(json.dumps(summ), flush=True)
    ok = [r["episode_score"] for r in results]
    print(json.dumps({
        "n": len(results), "mean_score": sum(ok) / len(ok),
        "min": min(ok), "max": max(ok),
        "protective_stops": sum("protective" in str(r["ending"])
                                for r in results),
        "drops": sum(r["ending"] == "dropped" for r in results),
        "wall_max_s": max(r["wall_s"] for r in results),
        "wall_per_sim_max": max(r["wall_per_sim"] for r in results)}))


if __name__ == "__main__":
    main()
