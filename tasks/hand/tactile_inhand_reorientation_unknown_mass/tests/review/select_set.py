"""Run the pre-registered selection in tests/hidden/selection.json.

Executes rule_version 1 verbatim: every listed (seed, shape) candidate is
built as sampling.episode_from_seed(seed, DEFAULT_CONFIG, forced_shape=shape)
on its pool's hand (hidden: config hand_seed; training: the selection's
training_hand_seed) and run once by the frozen privileged oracle. A
candidate is admitted when the episode builds (no TargetsUnavailable, a
seated start) AND the oracle scores episode_score >= 0.95 with ending
"completed".

    python select_set.py --shard K/N --jobs 2        # one jsonl row per candidate
    python select_set.py --apply rows.jsonl          # fill selection.json + seeds.json

The frozen hashes are verified before any run; a mismatch aborts.
"""

import argparse
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

TASK = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(TASK, "solution", "oracle"))
sys.path.insert(0, os.path.join(TASK, "tests"))

from inhandcell import cell as cellmod, config, sampling, wire  # noqa: E402
import oracle_ctrl  # noqa: E402

SELECTION = os.path.join(TASK, "tests", "hidden", "selection.json")
SEEDS_OUT = os.path.join(TASK, "tests", "hidden", "seeds.json")


REPO = os.path.abspath(os.path.join(TASK, "..", "..", ".."))


def _tree_hash(root, skip_names=()):
    """sha256 over the sorted relative paths and bytes of every file."""
    h = hashlib.sha256()
    files = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d != "__pycache__"]
        for fn in filenames:
            if fn in skip_names or fn.endswith(".pyc"):
                continue
            files.append(os.path.join(dirpath, fn))
    for path in sorted(files):
        rel = os.path.relpath(path, REPO)
        h.update(rel.encode())
        with open(path, "rb") as f:
            h.update(f.read())
    return h.hexdigest()


def check_frozen(selection):
    cell = _tree_hash(os.path.join(TASK, "tests", "inhandcell"))
    oracle = _tree_hash(os.path.join(TASK, "solution", "oracle"),
                        skip_names=("oracle_token",))
    fr = selection["frozen"]
    if cell != fr["cell_sha256"]:
        raise SystemExit(
            f"frozen cell hash mismatch: {cell} != {fr['cell_sha256']}")
    if oracle != fr["oracle_sha256"]:
        raise SystemExit(
            f"frozen oracle hash mismatch: {oracle} != {fr['oracle_sha256']}")


def candidates(selection):
    """(pool, shape, index, seed, hand_seed) for every listed candidate."""
    cfg = config.DEFAULT_CONFIG
    jobs = []
    for pool in ("hidden", "training"):
        hand_seed = (cfg["hand_seed"] if pool == "hidden"
                     else selection["training_hand_seed"])
        for shape, seeds in selection["candidates"][pool].items():
            for idx, seed in enumerate(seeds):
                jobs.append((pool, shape, idx, int(seed), int(hand_seed)))
    return jobs


def run_candidate(pool, shape, index, seed, hand_seed):
    cfg = config.DEFAULT_CONFIG
    entry = {"pool": pool, "shape": shape, "index": index, "seed": seed}
    try:
        ep = sampling.episode_from_seed(seed, cfg, forced_shape=shape)
    except sampling.TargetsUnavailable as e:
        return {**entry, "admitted": False, "error": f"TargetsUnavailable: {e}",
                "episode_score": None, "ending": None, "targets": None,
                "peak_object_load_n": None, "peak_tip_force_n": None,
                "sim_s": None, "wall_s": None}
    cell = cellmod.Cell(ep, sampling.hand_nuisance(hand_seed), cfg,
                        leap_dir=os.environ["INHAND_LEAP_DIR"])
    oracle = oracle_ctrl.Oracle()
    t0 = time.time()
    try:
        obs = cell.reset()
    except (RuntimeError, sampling.TargetsUnavailable) as e:
        cell.close()
        return {**entry, "admitted": False,
                "error": f"{type(e).__name__}: {e}",
                "episode_score": None, "ending": None, "targets": None,
                "peak_object_load_n": None, "peak_tip_force_n": None,
                "sim_s": None, "wall_s": None}
    done = False
    try:
        while not done:
            obs_json = json.loads(json.dumps(
                {**wire.obs_to_json(obs), "_gt": cell.ground_truth()}))
            action = oracle.act(obs["t"], obs_json)
            obs, done, info = cell.step(action)
    except sampling.TargetsUnavailable as e:
        cell.close()
        return {**entry, "admitted": False, "error": f"TargetsUnavailable: {e}",
                "episode_score": None, "ending": None, "targets": None,
                "peak_object_load_n": None, "peak_tip_force_n": None,
                "sim_s": None, "wall_s": None}
    wall = time.time() - t0
    summ = cell.summary()
    cell.close()
    score = summ["episode_score"]
    ending = summ["ending"]
    return {**entry,
            "admitted": bool(score >= 0.95 and ending == "completed"),
            "error": None,
            "episode_score": score,
            "ending": ending,
            "targets": summ["targets"],
            "peak_object_load_n": summ["peak_object_load_n"],
            "peak_tip_force_n": summ["peak_tip_force_n"],
            "sim_s": summ["ticks"] / cfg["control_hz"],
            "wall_s": round(wall, 1)}


def _run(job):
    return run_candidate(*job)


def apply_rows(selection, rows):
    """Fill runs/chosen in selection.json and write seeds.json."""
    by_key = {(r["pool"], r["shape"], r["index"]): r for r in rows}
    runs = []
    for pool in ("hidden", "training"):
        for shape, seeds in selection["candidates"][pool].items():
            for idx in range(len(seeds)):
                r = by_key.get((pool, shape, idx))
                if r is None:
                    raise SystemExit(
                        f"missing row for {pool}/{shape}[{idx}]")
                runs.append(r)
    selection["runs"] = runs
    chosen = {"hidden": {}, "training": {}, "admission": {}}
    for pool, quota in (("hidden", 2), ("training", 4)):
        for shape in selection["candidates"][pool]:
            ok = [r for r in runs
                  if r["pool"] == pool and r["shape"] == shape]
            admitted = [r for r in ok if r["admitted"]]
            chosen[pool][shape] = {
                "indices": [r["index"] for r in admitted[:quota]],
                "seeds": [r["seed"] for r in admitted[:quota]],
                "scores": [r["episode_score"] for r in admitted[:quota]],
            }
            chosen["admission"][f"{pool}/{shape}"] = {
                "admitted": len(admitted), "candidates": len(ok)}
            if len(admitted) < quota:
                chosen[pool][shape]["shortfall"] = quota - len(admitted)
    selection["chosen"] = chosen
    seeds_doc = {
        "hidden": [{"shape": s, "seed": sd}
                   for s, c in chosen["hidden"].items()
                   for sd in c["seeds"]],
        "training": [{"shape": s, "seed": sd}
                     for s, c in chosen["training"].items()
                     for sd in c["seeds"]],
        "note": ("hidden and training sets chosen by the pre-registered "
                 "rule of selection.json (rule version "
                 f"{selection['rule_version']}): first 2 (hidden) "
                 "and first 4 (training) admitted candidates per shape in "
                 "listed order"),
    }
    return seeds_doc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", help="K/N: run the K-th of N shards")
    ap.add_argument("--skip", type=int, default=0,
                    help="drop the first N jobs of the shard (resume)")
    ap.add_argument("--only", help="comma list of pool:shape:lo-hi index "
                    "ranges to run (amendment batches)")
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--apply", metavar="ROWS_JSONL",
                    help="merge collected rows into selection.json")
    args = ap.parse_args()

    selection = json.load(open(SELECTION))
    check_frozen(selection)

    if args.apply:
        rows = [json.loads(l) for l in open(args.apply)]
        seeds_doc = apply_rows(selection, rows)
        with open(SELECTION, "w") as f:
            json.dump(selection, f, indent=1)
        with open(SEEDS_OUT, "w") as f:
            json.dump(seeds_doc, f, indent=1)
        print(json.dumps(selection["chosen"], indent=1))
        return

    jobs = candidates(selection)
    if args.only:
        keep = set()
        for spec in args.only.split(","):
            pool, shape, rng = spec.split(":")
            lo, hi = (int(x) for x in rng.split("-"))
            keep.add((pool, shape, lo, hi))
        jobs = [j for j in jobs
                if any(j[0] == p and j[1] == s and lo <= j[2] <= hi
                       for p, s, lo, hi in keep)]
    if args.shard:
        k, n = (int(x) for x in args.shard.split("/"))
        jobs = jobs[k::n]
    jobs = jobs[args.skip:]
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        for entry in pool.map(_run, jobs):
            print(json.dumps(entry), flush=True)


if __name__ == "__main__":
    main()
