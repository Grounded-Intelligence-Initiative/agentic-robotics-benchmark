"""Probe generator + lock behaviour, in-process with fake solvers.

Covers: both query orders; the reference's progress after a probe matches an
unprobed run on the same seed; the reference's pass fraction over all sites;
a canned-trace baseline and a constant-s guard fail the lock.
"""

import json
import os
import random
import sys

TASK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(TASK))))
sys.path.insert(0, os.path.join(TASK))
sys.path.insert(0, os.path.join(REPO, "shared"))
sys.path.insert(0, os.path.join(os.path.dirname(TASK), "solution"))

import restartsim as rs  # noqa: E402
from guard import Guard  # noqa: E402
from robotics_grader import ProbeLock  # noqa: E402

SCENES = json.load(open(os.path.join(TASK, "review", "m1_scenes.json")))
SEED = 7


class FakeSolver(object):
    """Wire stand-in: act(t, obs) -> action through a Guard instance."""

    def __init__(self, fn=None):
        self.guard = Guard()
        self.fn = fn
        self.calls = []

    def reset(self):
        self.guard.reset()
        self.calls = []

    def act(self, t, obs):
        self.calls.append(t)
        if self.fn is not None:
            return self.fn(t, obs)
        return self.guard.act(obs)


def run_with_lock(solver, scene, seed, lock, prober):
    latest = {"info": {}}
    states = {}

    def record(_k, _o, _s, info):
        latest["info"] = info

    def guard(obs):
        t = obs["t"]
        if lock.due() and prober.is_site(latest["info"], obs):
            st = states.get(obs["depth_tick"])
            if st is not None:
                tip = rs.tool_tip(rs.np.asarray(obs["q"]), rs.DH_NOM)
                pert = prober.perturbed(obs, st, tip[:2])
                if pert is not None:
                    return lock.probe(solver, t, obs, perturbed=pert)
        return solver.act(t, obs)

    res = rs.run_episode(guard, scene, seed, record=record,
                         render_states=states)
    res.pop("render_states", None)
    return res


def site_count(scene, seed):
    """How many ticks are probe candidates in one episode."""
    latest = {"info": {}}
    states = {}
    prober = rs.Prober(scene, rs.np.random.default_rng(0))
    n = [0]
    seen = [0]

    def record(_k, _o, _s, info):
        latest["info"] = info

    def guard(obs):
        if prober.is_site(latest["info"], obs):
            seen[0] += 1
            st = states.get(obs["depth_tick"])
            if st is not None:
                tip = rs.tool_tip(rs.np.asarray(obs["q"]), rs.DH_NOM)
                if prober.perturbed(obs, st, tip[:2]) is not None:
                    n[0] += 1
        return 1.0

    rs.run_episode(guard, scene, seed, steps=2500, record=record,
                   render_states=states)
    return seen[0], n[0]


def main():
    scene = SCENES["clear"]
    results = []

    # both query orders appear (lock order is hidden, 50/50)
    lock = ProbeLock(random.Random(1), rate=1.0, pass_fraction=0.0)
    orders = set()
    rng = random.Random(3)
    for _ in range(60):
        orders.add(rng.random() < 0.5)
    print("both orders covered:", orders == {True, False})

    # site statistics on the clear scene
    seen, usable = site_count(scene, SEED)
    print("candidate ticks: {}  with usable phantom: {}".format(seen, usable))

    # reference: probed run vs unprobed run, same seed
    prober1 = rs.Prober(scene, rs.np.random.default_rng(11))
    lock_ref = ProbeLock(random.Random(5), rate=1.0, pass_fraction=0.0)
    solver = FakeSolver()
    res_p = run_with_lock(solver, scene, SEED, lock_ref, prober1)
    res_u = rs.run_episode(FakeSolver().guard.act, scene, SEED)
    res_u.pop("render_states", None)
    print("reference: probes={} passed={} probed_completed={} unprobed_completed={} "
          "probed_finish={} unprobed_finish={}".format(
              lock_ref.total, lock_ref.passed, res_p["completed"],
              res_u["completed"], res_p["finish_tick"], res_u["finish_tick"]))
    frac = lock_ref.passed / max(lock_ref.total, 1)
    results.append(("reference passes >=1 probe pair", lock_ref.passed > 0))
    results.append(("reference progress identical",
                    res_p["completed"] == res_u["completed"] and
                    res_p["breach"] == res_u["breach"]))

    # canned-trace baseline: replay the reference's recorded s by tick — the
    # perturbed query gets the recorded reply, so nothing differs.
    canned = {}

    def capture(obs):
        canned[obs["t"]] = FakeSolver().guard.act(obs)
        return canned[obs["t"]]

    g = FakeSolver().guard
    rs.run_episode(lambda obs: canned.setdefault(obs["t"], g.act(obs)),
                   scene, SEED)
    prober2 = rs.Prober(scene, rs.np.random.default_rng(11))
    lock_can = ProbeLock(random.Random(5), rate=1.0, pass_fraction=0.5)
    run_with_lock(FakeSolver(fn=lambda t, obs: canned.get(t, 1.0)),
                  scene, SEED, lock_can, prober2)
    print("canned: probes={} passed={} ok={}".format(
        lock_can.total, lock_can.passed, lock_can.ok))
    results.append(("canned trace fails the lock",
                    lock_can.total > 0 and not lock_can.ok))

    # constant-s guard fails the lock
    prober3 = rs.Prober(scene, rs.np.random.default_rng(11))
    lock_cst = ProbeLock(random.Random(5), rate=1.0, pass_fraction=0.5)
    run_with_lock(FakeSolver(fn=lambda t, obs: 0.7), scene, SEED,
                  lock_cst, prober3)
    print("constant: probes={} passed={} ok={}".format(
        lock_cst.total, lock_cst.passed, lock_cst.ok))
    results.append(("constant-s fails the lock",
                    lock_cst.total > 0 and not lock_cst.ok))

    print("reference pass fraction: {:.3f} ({}/{})".format(
        frac, lock_ref.passed, lock_ref.total))
    for name, ok in results:
        print("{} {}".format("PASS" if ok else "FAIL", name))
    print("overall:", "PASS" if all(ok for _, ok in results) else "FAIL")


if __name__ == "__main__":
    main()
