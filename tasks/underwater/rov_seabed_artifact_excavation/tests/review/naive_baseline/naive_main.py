"""A naive baseline (maintainers' review only): the reference's script (oracle.py, copied in beside this file)
without calibration and without any knowledge of the breakout force: it plans with the grid frame at its charted
pose (the work order's chart: origin, heading 0) and each find at its survey position from the work order, and it
grips and pulls at once, with no dredging and no waiting. Everything else (the vehicle's own pose, the finds'
attitudes and limits) it still reads from the truth. With NAIVE_CALIBRATED=1 in its run.sh it knows the true poses
and only pulls at once. Needs the oracle token (run it with the reference's .oracle_token)."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402

import oracle_main  # noqa: E402
from oracle import Oracle, rotz  # noqa: E402


def nominalise(T, order):
    T = dict(T)
    T["frame_pos"], T["frame_yaw"] = [0.0, 0.0, 0.0], 0.0
    survey = {f["id"]: f["survey_xy"] for f in order["finds"]}
    finds = []
    for f in T["finds"]:
        f = dict(f)
        xy = survey[f["id"]]
        f["pos"] = [float(xy[0]), float(xy[1]), f["pos"][2]]
        finds.append(f)
    T["finds"] = finds
    return T


CALIBRATED = os.environ.get("NAIVE_CALIBRATED") == "1"   # the variant that knows the true poses (pulls at once)


class NaiveOracle(Oracle):
    def act(self, obs):
        if not CALIBRATED:
            obs = dict(obs, truth=nominalise(obs["truth"], obs["order"]))
        return Oracle.act(self, obs)

    def recover(self, fid, slot):
        f = self.find(fid)
        if f["broken"]:
            return
        ok = yield from self.grab(fid)
        if not ok:
            return
        yield from self.basket(fid, slot)


oracle_main.Oracle = NaiveOracle

if __name__ == "__main__":
    oracle_main.main()
