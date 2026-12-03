"""Run an in-process controller on one episode and print the summary JSON."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from inhandcell import cell, config, sampling  # noqa: E402


def hold_still(obs):
    return {"q": np.asarray(config.DEFAULT_CONFIG["q_home"]), "hold": True}


GRASP = np.array([1.0, 0.0, 0.8, 0.8,
                  1.0, 0.0, 0.8, 0.8,
                  1.0, 0.0, 0.8, 0.8,
                  0.3, 0.3, 1.2, 0.8])


class GraspAndHold:
    def __init__(self, ramp_ticks=30):
        self.ramp_ticks = ramp_ticks

    def __call__(self, obs):
        alpha = min(1.0, (obs["t"] + 1) / self.ramp_ticks)
        return {"q": alpha * GRASP, "hold": obs["t"] >= self.ramp_ticks}


CONTROLLERS = {"hold": hold_still, "grasp": GraspAndHold()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--shape", choices=("cuboid","cylinder","prism","bracket","mug","capsule"))
    ap.add_argument("--controller", choices=CONTROLLERS, default="hold")
    ap.add_argument("--hand-seed", type=int, default=None)
    args = ap.parse_args()
    cfg = config.DEFAULT_CONFIG
    ep = sampling.episode_from_seed(args.seed, cfg, forced_shape=args.shape)
    nuisance = sampling.hand_nuisance(
        cfg["hand_seed"] if args.hand_seed is None else args.hand_seed)
    c = cell.Cell(ep, nuisance, cfg, __import__("inhandcell.model",
                                              fromlist=["leap_dir"]).leap_dir())
    obs = c.reset()
    controller = CONTROLLERS[args.controller]
    done = False
    while not done:
        obs, done, info = c.step(controller(obs))
    print(json.dumps(c.summary()))
    c.close()


if __name__ == "__main__":
    main()
