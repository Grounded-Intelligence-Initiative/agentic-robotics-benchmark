"""Pilot for narrowing the COM-offset draw (P1/P2 vs current config P0).

Each pilot setting overrides only the `mass` sub-config; episodes are
drawn fresh from dev seeds 9000-9011 (2 per shape, forced shape, hidden
hand). Every episode runs twice: the frozen G3 oracle on its exact
parameters ("oracle") and H0 (same planner, nominal object params, zero
nuisance, true state — honest.py's machinery).

    python3 pilot_mass.py --setting p1 [--shard K/N] [--jobs 2]
    python3 pilot_mass.py --stats          # |COM|/half-extent distribution

Emits one jsonl row per episode per mode on stdout.
"""

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import honest  # noqa: E402

TASK = honest.TASK
sys.path.insert(0, os.path.join(TASK, "solution", "oracle"))
sys.path.insert(0, os.path.join(TASK, "tests"))

from inhandcell import cell as cellmod, config, sampling, wire  # noqa: E402
import oracle_ctrl  # noqa: E402

SETTINGS = {
    "p1": {"com_offset_fraction": [0.10, 0.20], "weight_fraction": 0.40},
    "p2": {"com_offset_fraction": [0.00, 0.10], "weight_fraction": 0.30},
    "p3": {"com_offset_fraction": [0.00, 0.10], "weight_fraction": 0.30,
           "fill_fraction": 1.0},
}
# pilot1 used seeds 9000-9011 (2/shape); pilot2 pairs on 9100-9123 (4/shape)
DEV_SEEDS = {s: [9100 + 4 * i, 9101 + 4 * i, 9102 + 4 * i, 9103 + 4 * i]
             for i, s in enumerate(("cuboid", "hexprism", "prism",
                                    "bracket", "tee", "mug"))}


def pilot_cfg(setting):
    cfg = dict(config.DEFAULT_CONFIG)
    cfg["mass"] = dict(cfg["mass"])
    cfg["mass"].update(SETTINGS.get(setting, {}))
    return cfg


def run_episode(mode, setting, shape, idx, seed):
    cfg = pilot_cfg(setting)
    ep = sampling.episode_from_seed(seed, cfg, forced_shape=shape)
    cell = cellmod.Cell(ep, sampling.hand_nuisance(cfg["hand_seed"]), cfg,
                        leap_dir=os.environ["INHAND_LEAP_DIR"])
    try:
        obs = cell.reset()
    except sampling.TargetsUnavailable:
        return {"mode": mode, "setting": setting, "shape": shape,
                "index": idx, "seed": seed, "error": "TargetsUnavailable"}
    if mode == "oracle":
        gt_ep = cell.episode.to_json()
        gt_nu = cell.nuisance.to_json()
        oracle = oracle_ctrl.Oracle()
    else:  # h0: nominal object params, zero nuisance, true state
        gt_ep = honest.nominal_episode(cell.episode, cfg).to_json()
        gt_nu = honest.ZERO_NUISANCE.to_json()
        oracle = oracle_ctrl.Oracle()
    t0 = time.time()
    done = False
    while not done:
        gt = cell.ground_truth()
        obs_json = json.loads(json.dumps({
            **wire.obs_to_json(obs),
            "_gt": {"state": gt["state"],
                    "episode": gt_ep, "hand_nuisance": gt_nu}}))
        obs, done, _ = cell.step(oracle.act(obs["t"], obs_json))
    wall = time.time() - t0
    summ = cell.summary()
    sim_s = summ["ticks"] / cfg["control_hz"]
    summ.update({"mode": mode, "setting": setting, "index": idx,
                 "com_offset_achieved": ep.com_offset_achieved,
                 "wall_s": round(wall, 1), "sim_s": sim_s,
                 "wall_per_sim": round(wall / max(sim_s, 1e-9), 3)})
    cell.close()
    return summ


def _run(a):
    return run_episode(*a)


def _draw(arg):
    seed, cfg, shape = arg
    from inhandcell import catalog as cat
    ep = sampling.episode_from_seed(seed, cfg, forced_shape=shape)
    com = np.asarray(ep.com)
    ncom = np.linalg.norm(com)
    he = float(np.abs(cat.surface_points(shape) @ (com / ncom)).max()) \
        if ncom > 0 else 1.0
    return ep.com_offset_achieved, ncom / he


def stats(setting, shard, nshards, jobs, n=2000):
    """|COM offset| distribution for one setting: achieved fraction
    (|com.d|/half-extent, the draw's own metric) and |com|/half-extent
    along the com direction, over n draws per shape (sharded by draw)."""
    cfg = pilot_cfg(setting)
    draws = [i for i in range(n) if i % nshards == shard]
    for shape in DEV_SEEDS:
        work = [(500000 + i, cfg, shape) for i in draws]
        with ProcessPoolExecutor(jobs) as ex:
            got = list(ex.map(_draw, work))
        ach = [g[0] for g in got]
        frac = [g[1] for g in got]
        print(f"{setting} {shape:9s} n={len(ach)} achieved med "
              f"{np.median(ach):.3f} p90 {np.quantile(ach, .9):.3f} | "
              f"|com|/he med {np.median(frac):.3f} "
              f"p90 {np.quantile(frac, .9):.3f}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--setting", choices=("p0", "p1", "p2", "p3"))
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--shard", default="1/1")
    ap.add_argument("--stats", action="store_true")
    args = ap.parse_args()
    k, n = (int(x) for x in args.shard.split("/"))
    if args.stats:
        stats(args.setting, k - 1, n, args.jobs)
        return
    k, n = (int(x) for x in args.shard.split("/"))
    jobs = [(shape, i, s) for shape, seeds in DEV_SEEDS.items()
            for i, s in enumerate(seeds)]
    mine = [j for i, j in enumerate(jobs) if i % n == k - 1]
    work = [(mode, args.setting, s, i, sd)
            for s, i, sd in mine for mode in ("oracle", "h0")]
    with ProcessPoolExecutor(args.jobs) as ex:
        for row in ex.map(_run, work):
            print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
