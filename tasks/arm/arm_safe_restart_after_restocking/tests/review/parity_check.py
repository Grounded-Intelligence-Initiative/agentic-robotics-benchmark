"""Parity check for the task skeleton.

1. tests/restartsim.py == environment/sim/restartsim.py (the image's compiled
   copy), the two kinematics.py copies are byte-identical, the payload
   kinematics.py equals the generated extract of the sim, and the vendored
   robotics_grader kit is byte-identical to shared/.
2. run_practice.py's episode loop and verify.py's run_episode_wire give
   identical per-episode outcomes for the same scene, seed and the reference
   guard over the wire.
"""

import filecmp
import hashlib
import json
import os
import random
import shutil
import subprocess
import sys
import tempfile

TASK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(TASK))))
sys.path.insert(0, TASK)
sys.path.insert(0, os.path.join(REPO, "shared"))
sys.path.insert(0, os.path.join(TASK, "review"))
sys.path.insert(0, os.path.normpath(os.path.join(
    TASK, "..", "environment", "setup", "payload", "practice")))

import restartsim as rs  # noqa: E402
from robotics_grader import ProbeLock  # noqa: E402
import verify  # noqa: E402
import run_practice  # noqa: E402

KEYS = ["completed", "eligible", "breach", "breach_tick", "route_log",
        "retries", "skips", "hold_ticks", "finish_tick", "credited"]


def sha(path):
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def check_identity():
    src = os.path.join(TASK, "restartsim.py")
    copies = [os.path.normpath(os.path.join(
                  TASK, "..", "environment", "sim", "restartsim.py"))]
    ok = True
    for c in copies:
        same = sha(src) == sha(c)
        ok &= same
        print("{} {} == tests/restartsim.py".format(
            "PASS" if same else "FAIL", os.path.normpath(c)))
    # kinematics.py: solution's copy == payload's, and payload's == the
    # generated extract of the sim
    import make_kinematics
    payload_kin = os.path.normpath(os.path.join(
        TASK, "..", "environment", "setup", "payload", "docs",
        "kinematics.py"))
    solution_kin = os.path.join(TASK, "..", "solution", "kinematics.py")
    same = sha(payload_kin) == sha(solution_kin)
    ok &= same
    print("{} solution/kinematics.py == payload docs/kinematics.py".format(
        "PASS" if same else "FAIL"))
    extract = make_kinematics.build()
    same = open(payload_kin).read() == extract
    ok &= same
    print("{} payload docs/kinematics.py == generated extract".format(
        "PASS" if same else "FAIL"))
    kit_src = os.path.join(REPO, "shared", "robotics_grader")
    kit_dst = os.path.join(TASK, "robotics_grader")
    same = all(
        filecmp.cmp(os.path.join(kit_src, f), os.path.join(kit_dst, f),
                    shallow=False)
        for f in os.listdir(kit_src) if f.endswith(".py"))
    ok &= bool(same)
    print("{} vendored robotics_grader == shared/robotics_grader".format(
        "PASS" if same else "FAIL"))
    return ok


def check_loop_parity():
    """Same scene+seed+reference guard through both episode drivers."""
    sub = tempfile.mkdtemp(prefix="parity-sub-")
    for f in ("guard.py", "kinematics.py"):
        shutil.copy(os.path.join(TASK, "..", "solution", f), sub)
    with open(os.path.join(sub, "run.sh"), "w") as fh:
        fh.write("#!/usr/bin/env bash\ncd \"$(dirname \"$0\")\"\n"
                 "exec {} guard.py\n".format(sys.executable))
    scene = json.load(open(os.path.join(TASK, "scenes", "clear.json")))
    seed = 424242

    # verify.py's loop (ProbeLock from the kit, real lock object)
    lock = ProbeLock(random.Random(9), rate=0.05, pass_fraction=0.25)
    wire1 = run_practice.Wire(sub)
    wire1.start()
    try:
        wire1.reset()
        prober = rs.Prober(scene, rs.np.random.default_rng(1))
        res_v = verify.run_episode_wire(wire1, lock, scene, seed, prober, vary=False)
        probes_v = (lock.total, lock.passed)
    finally:
        wire1.stop()

    # run_practice.py's loop
    wire2 = run_practice.Wire(sub)
    wire2.start()
    try:
        wire2.reset()
        rng = rs.np.random.default_rng(1)
        prober = rs.Prober(scene, rs.np.random.default_rng(1))
        res_p, total, passed = run_practice.run_episode(
            wire2, scene, seed, prober, rng)
    finally:
        wire2.stop()
    shutil.rmtree(sub, ignore_errors=True)

    ok = True
    for k in KEYS:
        match = res_v.get(k) == res_p.get(k)
        ok &= match
        print("{} field {}: verify={!r} practice={!r}".format(
            "PASS" if match else "FAIL", k, res_v.get(k), res_p.get(k)))
    print("probes: verify={} practice={} (drivers draw their own probe "
          "schedules; trajectories must match, counts need not)".format(
              probes_v, (total, passed)))
    return ok


def main():
    ok1 = check_identity()
    ok2 = check_loop_parity()
    ok = ok1 and ok2
    print("overall:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
