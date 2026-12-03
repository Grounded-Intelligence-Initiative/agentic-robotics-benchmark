"""Generate the six 45 s practice sessions in /home/user/logs/ during setup.

Uses practice seeds starting at BASE_PRACTICE_SEED = 500000 and writes
session_00.npz..session_05.npz using FleetSupervisor and sim.run_shift.
"""

from __future__ import annotations

import json
import os
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402

import sim  # noqa: E402
from ref_supervisor import FleetSupervisor  # noqa: E402

BASE_PRACTICE_SEED = 500000
PRACTICE_SPECS = [
    ("nominal", True),
    ("nominal", False),
    ("blind_corner", True),
    ("blind_corner", False),
    ("stress", True),
    ("stress", False),
]


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit("Usage: gen_logs.py <out_logs_dir>")
    out_dir = sys.argv[1]
    os.makedirs(out_dir, exist_ok=True)
    seed = BASE_PRACTICE_SEED
    for idx, (mode, canonical) in enumerate(PRACTICE_SPECS):
        while True:
            sp = sim.generate_shift(seed, mode=mode, canonical=canonical)
            sup = FleetSupervisor()
            res = sim.run_shift(sp, sup.act, record_log=True, render_cameras=True)
            seed += 1
            if (not res["contact"]) and (res["breach"] is None) and (res["progress_at_92"] >= 4.0):
                break
        sp.quota_progress = round(float(res["progress_at_92"]), 4)
        frames = res["frames"]
        np.savez_compressed(
            os.path.join(out_dir, f"session_{idx:02d}.npz"),
            floor_json=json.dumps(sim.floor_obs_dict(sp)),
            meta_json=json.dumps({"mode": mode, "canonical": canonical, "dt": sim.DT}),
            t=np.array([fr["t"] for fr in frames], dtype=np.int32),
            odom=np.array([fr["odom"] for fr in frames], dtype=np.float32),
            telemetry=np.array([fr["telemetry"] for fr in frames], dtype=np.float32),
            depth_mm=np.stack([fr["depth_mm"] for fr in frames], axis=0).astype(np.uint16),
            ir=np.stack([fr["ir"] for fr in frames], axis=0).astype(np.uint8),
            scales=np.array([fr["s"] for fr in frames], dtype=np.float32),
        )


if __name__ == "__main__":
    main()
