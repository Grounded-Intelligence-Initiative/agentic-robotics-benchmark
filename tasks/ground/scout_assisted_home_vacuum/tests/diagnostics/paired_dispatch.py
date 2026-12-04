"""Replay identical physical actions after changing only the work slips or photo filings."""

import argparse
import json

from ego_reference import Pilot, Simulation


def record(seed, order):
    s = Simulation(seed, order_key=order)
    try:
        pilot, tape = Pilot(s), []
        for _ in range(s.budget):
            action = pilot.act()
            tape.append(action)
            s.advance(action)
            if s.result()["success"]:
                break
        if not s.result()["success"]:
            raise RuntimeError(
                f"positive witness failed for seed={seed}, order={order}: {s.result()}"
            )
        return tape
    finally:
        s.close()


def replay(seed, order, tape, filing="normal"):
    s = Simulation(seed, order_key=order)
    try:
        for origin in tape:
            action = dict(origin)
            if filing == "none":
                action.pop("photo", None)
            elif filing == "swapped" and action.get("photo"):
                action["photo"] = {"study": "reading", "reading": "study"}[
                    action["photo"]
                ]
            s.advance(action)
            if s.result()["success"]:
                break
        return s.result()
    finally:
        s.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=617)
    ap.add_argument(
        "--orders", nargs="+", type=int, default=[0, 1, 2, 3], choices=range(4)
    )
    args = ap.parse_args()
    for origin in args.orders:
        tape = record(args.seed, origin)
        out = [replay(args.seed, target, tape) for target in range(4)]
        controls = {k: replay(args.seed, origin, tape, k) for k in ("none", "swapped")}
        verdict = {
            "seed": args.seed,
            "source_order": origin,
            "target_success": [v["success"] for v in out],
            "target_diagnostic": [v["score"] for v in out],
            "photo_controls": {
                k: {
                    "success": v["success"],
                    "verified_photos": v["verified_photos"],
                    "clean_fraction": v["clean_fraction"],
                    "parked": v["parked"],
                }
                for k, v in controls.items()
            },
        }
        print(json.dumps(verdict), flush=True)
        if verdict["target_success"] != [j == origin for j in range(4)] or any(
            v["success"] for v in controls.values()
        ):
            raise RuntimeError(
                "counterfactual test did not discriminate the changed requirement"
            )
