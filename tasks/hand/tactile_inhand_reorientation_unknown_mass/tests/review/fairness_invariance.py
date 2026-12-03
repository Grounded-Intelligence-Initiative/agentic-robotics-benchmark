"""Fairness invariance test for the tactile-drift change (option A + L4):
the oracle's trajectory, state and score on a fixed hidden seed must match
the pre-change code bit for bit.

  --capture   run the episode and write the reference JSON (per-tick
              sha256 of the ground-truth integration state and of the
              oracle's action, plus the episode summary)
  --check     re-run and compare every hash and the score

Run inside the task image (INHAND_LEAP_DIR=tests/leap_hand). The reference
file is committed under tests/review/fairness/.
"""

import argparse
import hashlib
import json
import os
import sys

import numpy as np

TASK = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(TASK, "solution", "oracle"))
sys.path.insert(0, os.path.join(TASK, "tests"))

from inhandcell import cell as cellmod, config, sampling, wire  # noqa: E402
import oracle_ctrl  # noqa: E402

REF = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                   "fairness", "reference.json")

# The hidden set's first episode (selection v2).
SEED = 6655341313602503011
SHAPE = "cuboid"
MAX_TICKS = 6000


def run():
    cfg = config.DEFAULT_CONFIG
    ep = sampling.episode_from_seed(SEED, cfg, forced_shape=SHAPE)
    cell = cellmod.Cell(ep, sampling.hand_nuisance(cfg["hand_seed"]), cfg,
                        leap_dir=os.environ["INHAND_LEAP_DIR"])
    obs = cell.reset()
    oracle = oracle_ctrl.Oracle()
    rows = []
    done = False
    while not done and obs["t"] < MAX_TICKS:
        gt = cell.ground_truth()
        obs_json = json.loads(json.dumps(wire.obs_to_json(obs)))
        obs_json["_gt"] = gt
        action = oracle.act(int(obs["t"]), obs_json)
        state_h = hashlib.sha256(
            np.asarray(gt["state"], dtype=np.float64).tobytes()).hexdigest()
        act_h = hashlib.sha256(
            json.dumps(action, sort_keys=True).encode()).hexdigest()
        rows.append([int(obs["t"]), state_h, act_h])
        obs, done, _ = cell.step(action)
    if done:
        score = cell.episode_score()
    else:
        score = (sum(t.get("credit") or 0.0 for t in cell.results)
                 / cell.config["targets"])
    summ = cell.summary()
    cell.close()
    return rows, score, summ


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("capture", "check"))
    args = ap.parse_args()
    rows, score, summ = run()
    if args.mode == "capture":
        os.makedirs(os.path.dirname(REF), exist_ok=True)
        json.dump({"seed": SEED, "shape": SHAPE, "score": score,
                   "ticks": rows}, open(REF, "w"))
        print(f"captured {len(rows)} ticks, score={score} -> {REF}")
        return
    ref = json.load(open(REF))
    bad = [a for a, b in zip(rows, ref["ticks"]) if a != b]
    ok = (len(rows) == len(ref["ticks"]) and not bad
          and score == ref["score"])
    print(json.dumps({"match": ok, "ticks": len(rows),
                      "ref_ticks": len(ref["ticks"]),
                      "mismatched": len(bad),
                      "score": score, "ref_score": ref["score"]}))
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
