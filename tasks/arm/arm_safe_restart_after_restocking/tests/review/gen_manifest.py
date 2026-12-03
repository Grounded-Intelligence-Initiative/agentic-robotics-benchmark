"""Scene-generation manifest (v2 part C): draw N scenes from a seed stream and
record families, rejected draws with reasons, and acceptance-check results.

    python gen_manifest.py [n_draws] [salt]

Default: 48 draws from the "calibration" stream (review tooling only). The
manifest goes to gen_manifest_<salt>.json beside this file.
"""

import hashlib
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
TASK = os.path.dirname(HERE)
sys.path.insert(0, TASK)
import restartsim as g  # noqa: E402


FAMILIES = ["A_blocked", "B_blocked", "clear", "low_only", "mixed"]


def draw_stream(salt, n, lo=0):
    """Yield (draw_index, scene) for the named stream. The stream is
    family-stratified: draw i targets FAMILIES[i % 5] and candidates of other
    families are rejected (logged), giving a roughly even family mix."""
    base = json.load(open(os.path.join(TASK, "scenes", "clear.json")))
    rows = []
    for i in range(lo, lo + n):
        seed = int.from_bytes(hashlib.sha256(
            "{}:{}".format(salt, i).encode()).digest()[:8], "little")
        rng = __import__("numpy").random.default_rng(seed)
        rejects = []
        t0 = time.time()
        scene = g.generate_scene(base, rng, reject_log=rejects,
                                 family_target=FAMILIES[i % len(FAMILIES)])
        rows.append({"draw": i, "family": scene["_family"],
                     "rejects": rejects, "n_rejects": len(rejects),
                     "objects": [
                         {"kind": o["kind"],
                          "size_xyz_m": [round(v, 4)
                                         for v in o["size_xyz_m"]],
                          "centre_xy": [round(v, 4)
                                        for v in o["centre_xy"]],
                          "yaw": round(o["yaw"], 4)}
                         for o in scene["_objects_post"]],
                     "seconds": round(time.time() - t0, 2)})
        print("[{}/{}] family={} rejects={} ({:.0f}s)".format(
            i + 1, lo + n, scene["_family"], len(rejects),
            time.time() - t0), file=sys.stderr, flush=True)
    return rows


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 48
    salt = sys.argv[2] if len(sys.argv) > 2 else "calibration"
    lo = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    rows = draw_stream(salt, n, lo)
    fams = {}
    for r in rows:
        fams[r["family"]] = fams.get(r["family"], 0) + 1
    reasons = {}
    for r in rows:
        for x in r["rejects"]:
            reasons[x] = reasons.get(x, 0) + 1
    out = {"salt": salt, "n": n, "families": fams,
           "acceptance": sum(1 for r in rows) / float(
               n + sum(r["n_rejects"] for r in rows)),
           "rejections": reasons, "draws": rows}
    path = os.path.join(HERE, "gen_manifest_{}.json".format(salt)
                        if lo == 0 else
                        "gen_manifest_{}_{}_{}.json".format(salt, lo, lo + n))
    with open(path, "w") as fh:
        json.dump(out, fh, indent=2)
    print(json.dumps({"salt": salt, "n": n, "families": fams,
                      "acceptance": out["acceptance"],
                      "rejections": reasons}, indent=2))
    print("wrote {}".format(path), file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
