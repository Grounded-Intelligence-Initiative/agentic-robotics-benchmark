"""Generate the practice payload: truth.json and scripted manipulation logs for the 3
practice objects (selection.json["practice"], on the TRAINING hand).

    INHAND_LEAP_DIR=<leap> python3 tests/review/make_practice.py <payload/practice dir>

Per object writes <shape>/truth.json (shape, scale, mass, COM, inertia, friction) and three
logs in the training-ground format plus the true pose per tick (the motion-capture
stand-in): hold_still.jsonl, yaw_sweep.jsonl, flip_attempt.jsonl.
"""

import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from inhandcell import cell as cellmod, config, sampling, wire  # noqa: E402


def make_cell(seed, shape, leap_dir):
    cfg = dict(config.DEFAULT_CONFIG)
    cfg["hand_seed"] = 7999500270599402466   # the training hand
    ep = sampling.episode_from_seed(seed, cfg, forced_shape=shape)
    return cellmod.Cell(ep, sampling.hand_nuisance(cfg["hand_seed"]), cfg,
                        leap_dir=leap_dir), cfg, ep


def q_home(cfg):
    return list(cfg["q_home"])


def script(name, t, cfg):
    """Scripted action for tick t of a manipulation (deterministic)."""
    q = q_home(cfg)
    if name == "hold_still":
        pass
    elif name == "yaw_sweep":
        ph = 2 * math.pi * t / 100.0
        q[12] += 0.5 * math.sin(ph)          # thumb base yaw, sweeps tangentially
        q[13] += 0.3 * math.sin(ph)
        q[14] += 0.2 * math.sin(ph)
    elif name == "flip_attempt":
        ramp = min(1.0, t / 60.0)
        for j in (2, 3, 6, 7, 10, 11):       # curl the three fingers harder
            q[j] += 0.35 * ramp
        q[12] += 0.6 * ramp
        q[13] += 0.5 * ramp
        if t > 120:                          # then push with the thumb tip
            q[14] += 0.5
            q[15] += 0.4
    return {"q": q, "hold": False}


def run_manipulation(cell, cfg, name, ticks):
    obs = cell.reset()
    out = []
    done = False
    for _ in range(ticks):
        if done:
            break
        action = script(name, obs["t"], cfg)
        obs, done, info = cell.step(action)
        out.append({
            "t": obs["t"], "obs": wire.obs_to_json(obs), "action": action,
            "true": {"pos_palm": cell.object_pos_palm().tolist(),
                     "quat_xyzw_palm": cell.object_quat_palm().tolist()}})
    ending = info.get("ending") if done else "scripted_end"
    return out, ending


def main():
    out_dir = sys.argv[1]
    leap = os.environ["INHAND_LEAP_DIR"]
    sel = json.load(open(os.path.join(HERE, "..", "hidden", "selection.json")))
    os.makedirs(out_dir, exist_ok=True)
    for entry in sel["practice"]:
        shape, seed = entry["shape"], entry["seed"]
        d = os.path.join(out_dir, shape)
        os.makedirs(d, exist_ok=True)
        cell, cfg, ep = make_cell(seed, shape, leap)
        truth = {"shape": shape, "seed": seed, "scale": ep.scale,
                 "mass_kg": ep.mass_kg, "com": list(ep.com),
                 "fullinertia": list(ep.fullinertia),
                 "friction": list(ep.friction)}
        with open(os.path.join(d, "truth.json"), "w") as f:
            json.dump(truth, f, indent=1)
        for name, ticks in (("hold_still", 250), ("yaw_sweep", 400),
                            ("flip_attempt", 400)):
            rows, ending = run_manipulation(cell, cfg, name, ticks)
            with open(os.path.join(d, name + ".jsonl"), "w") as f:
                f.write(json.dumps({"shape": shape, "manipulation": name,
                                    "ending": ending,
                                    "sim_s": round(rows[-1]["t"] / 50.0, 2)})
                        + "\n")
                for r in rows:
                    f.write(json.dumps(r) + "\n")
            print(shape, name, ending, len(rows), "ticks", flush=True)
        cell.close()


if __name__ == "__main__":
    main()
