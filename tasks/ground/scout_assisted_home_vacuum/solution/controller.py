"""RGB/odometry baseline: commission the bay visually, then explore without a map."""

import base64
from io import BytesIO
import json
import math
from pathlib import Path
import sys

import numpy as np
from PIL import Image
from public_depot import Depot


def image(s):
    return np.asarray(
        Image.open(BytesIO(base64.b64decode(s))).convert("RGB"), dtype=float
    )


class Baseline:
    def __init__(self, practice=None):
        self.avoid = 0
        self.air_z = 0.29
        self.yaw = 0.0
        self.pos = np.zeros(2)
        self.last_forward = False
        self.visits = {}
        self.depot = Depot(practice) if practice is not None else None

    def act(self, t, obs):
        f, r, turn = obs["body_delta"]["vacuum"]
        self.pos += np.array(
            (
                math.sin(self.yaw) * f + math.cos(self.yaw) * r,
                math.cos(self.yaw) * f - math.sin(self.yaw) * r,
            )
        )
        self.yaw += turn
        im = image(obs["ground"])
        self.air_z += obs["body_delta"]["drone"][2]
        if self.last_forward and abs(f) < 0.04:
            self.avoid = 4
        spot = im[66:91, 47:113]
        rr, gg, bb = spot.transpose(2, 0, 1)
        grains = (rr < 126) & (gg < 90) & (rr > 1.22 * gg) & (gg > 1.05 * bb)
        brush = int(grains.sum()) >= 10
        if self.avoid:
            left, right = 0.58, -0.42
            self.avoid -= 1
        else:
            cell = tuple((self.pos / 1.5).round().astype(int))
            self.visits[cell] = self.visits.get(cell, 0) + 1
            steer = 0.22 if self.visits[cell] > 8 else 0.03
            if brush:
                steer = float(
                    np.clip((np.where(grains)[1].mean() - 32) / 90, -0.25, 0.25)
                )
            left, right = 0.65 + steer, 0.65 - steer
        self.last_forward = left + right > 0.6
        lift = float(np.clip((1.35 - self.air_z) * 0.85, -0.48, 0.65))
        air = [0.48, 0.0, lift, 0.32 if t % 17 < 3 else 0.0]
        bay = self.depot.command(t, im, self.pos, self.yaw) if self.depot else None
        return {
            "vacuum": bay if bay is not None else [left, right, brush],
            "drone": air,
        }


if __name__ == "__main__":
    print("READY", flush=True)
    practice = json.loads(Path(__file__).with_name("commissioning.json").read_text())
    b = Baseline(practice)
    for line in sys.stdin:
        m = json.loads(line)
        if m["type"] == "act":
            out = {"action": b.act(m["t"], m["obs"])}
        else:
            b = Baseline(practice)
            out = {"ok": True}
        print(json.dumps(out), flush=True)
        if m["type"] == "close":
            break
