"""Per-shape centre-of-mass tolerance for the public catalogue.

For each catalogue shape, draw N episodes on the current config and report
the p99 of |com_axis| / half_extent_axis for each part-frame axis — the
published bound is each p99 rounded UP to 0.01. Run inside the task image:

    python3 tests/review/com_bounds.py [--jobs 4]

Output is a JSON table for catalog.json plus the raw med/p99 rows.
"""

import json
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

TASK = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(TASK, "tests"))

from inhandcell import catalog, config, sampling  # noqa: E402

N = 2000


def _draw(arg):
    seed, cfg, shape = arg
    ep = sampling.episode_from_seed(seed, cfg, forced_shape=shape)
    com = np.asarray(ep.com, dtype=float)
    he = catalog.half_extent(shape, np.eye(3)[0])
    half = np.array([catalog.half_extent(shape, ax) for ax in np.eye(3)])
    return np.abs(com) / half


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("-n", type=int, default=N)
    args = ap.parse_args()
    cfg = config.DEFAULT_CONFIG
    bounds = {}
    for shape in catalog.SHAPES:
        work = [(500000 + i, cfg, shape) for i in range(args.n)]
        with ProcessPoolExecutor(args.jobs) as ex:
            fr = np.array(list(ex.map(_draw, work)))
        med = np.median(fr, axis=0)
        p99 = np.quantile(fr, 0.99, axis=0)
        pub = [math.ceil(v * 100) / 100 for v in p99]
        bounds[shape] = pub
        print(f"{shape:9s} med {[round(v, 3) for v in med]}  "
              f"p99 {[round(v, 3) for v in p99]}  "
              f"published {pub}", flush=True)
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       "com_bounds.json")
    json.dump({"n": args.n, "axes": ["x", "y", "z"],
               "com_offset_fraction_bound": bounds},
              open(out, "w"), indent=1)
    print("wrote", out)


if __name__ == "__main__":
    main()
