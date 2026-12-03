"""Deterministic hidden-set selection for multi_amr_shared_aisle_supervision.

Examines sequential candidate seeds starting at BASE_SEED = 20261201 and keeps
8 nominal, 8 blind_corner, and 8 stress shifts where solution/supervisor.py
completes all 450 periods (45.0 s) with zero contacts, zero breaches,
progress_at_92 >= 4.0 (sampled at zero-based step t = 413, 41.4 s / 92% of the
shift), and identical final progress across two deterministic runs. Writes the
selected episodes to tests/hidden/episodes.json and the full candidate record to
tests/hidden/episode_selection.json.
"""

from __future__ import annotations

import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS_DIR = os.path.dirname(HERE)
TASK_DIR = os.path.dirname(TESTS_DIR)
sys.path.insert(0, TESTS_DIR)
sys.path.insert(0, os.path.join(TASK_DIR, "solution"))

import sim  # noqa: E402
from supervisor import FleetSupervisor  # noqa: E402

BASE_SEED = 20261201
PER_MODE = 8
MODES = ("nominal", "blind_corner", "stress")


def _run_ref(seed: int, mode: str, canonical: bool = False) -> tuple[sim.ShiftSpec, dict]:
    sp = sim.generate_shift(seed, mode=mode, canonical=canonical)
    sup = FleetSupervisor()
    res = sim.run_shift(sp, sup.act, record_log=False, render_cameras=True)
    return sp, res


def generate_hidden_set() -> None:
    selected = []
    audit = []
    seed_cursor = BASE_SEED
    for mode in MODES:
        kept = 0
        while kept < PER_MODE:
            seed = seed_cursor
            seed_cursor += 1
            _, r1 = _run_ref(seed, mode=mode, canonical=False)
            ok1 = (not r1["contact"]) and (r1["breach"] is None) and (r1["progress_at_92"] >= 4.0)
            rec = {
                "seed": seed,
                "mode": mode,
                "kept": False,
                "contact": r1["contact_reason"],
                "breach": r1["breach"],
                "progress": r1["progress"],
                "progress_at_92": r1["progress_at_92"],
            }
            if ok1:
                _, r2 = _run_ref(seed, mode=mode, canonical=False)
                ok2 = (
                    (not r2["contact"])
                    and (r2["breach"] is None)
                    and (abs(r2["progress"] - r1["progress"]) < 1e-6)
                )
                if ok2:
                    quota = round(float(r1["progress_at_92"]), 4)
                    ep_id = f"{mode}_{kept:02d}"
                    selected.append({
                        "id": ep_id,
                        "seed": seed,
                        "mode": mode,
                        "quota": quota,
                        "ref_progress": round(float(r1["progress"]), 4),
                    })
                    rec["kept"] = True
                    rec["id"] = ep_id
                    rec["quota"] = quota
                    kept += 1
                    print(f"[select] KEPT {ep_id:16s} seed={seed} quota={quota:.3f} ref_prog={r1['progress']:.3f}")
            if not rec["kept"]:
                print(f"[select] skip {mode:12s} seed={seed} contact={r1['contact_reason']} breach={r1['breach']} p92={r1['progress_at_92']:.3f}")
            audit.append(rec)

    out_dir = os.path.join(TESTS_DIR, "hidden")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "episodes.json"), "w") as f:
        json.dump({"episodes": selected}, f, indent=2)
        f.write("\n")
    with open(os.path.join(out_dir, "episode_selection.json"), "w") as f:
        json.dump(
            {
                "base_seed": BASE_SEED,
                "per_mode": PER_MODE,
                "total_candidates": len(audit),
                "total_kept": len(selected),
                "candidates": audit,
            },
            f,
            indent=2,
        )
        f.write("\n")
    print(f"[select] Saved {len(selected)} hidden episodes ({len(audit)} candidates examined).")


def main() -> None:
    t0 = time.monotonic()
    generate_hidden_set()
    print(f"[done] total wall={time.monotonic() - t0:.1f}s")


if __name__ == "__main__":
    main()
