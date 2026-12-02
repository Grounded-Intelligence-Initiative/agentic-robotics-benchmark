"""Maintainers' review checks for issues found on sibling tasks (tests/README.md section 5).

    MUJOCO_GL=egl python3 review/test_review.py        # from tests/; prints one line per check, exit status 0

1. budget: review/test_budget.py (an over-budget reply, an episode's last included, is not applied or scored);
2. probe copy: same keys and shapes as the real observation, no reported quantity computed from another (no tool
   pose), offsets within the stated bounds and above the real noise;
3. near plane: 0.0002 of the model's extent (under 2 mm);
4. status: over a reference run (the oracle's script in-process, the same truth it gets on the wire) every latch
   indicator equals the simulation's own constraint state at every step, the tool and gripper fields too;
5. retries: a grip, an engage, a berth and a tool change that cannot latch leave nothing behind, and the same command
   later, where it can latch, is judged afresh;
6. frames: drawn and charged once per camera bit of the applied action; a probe pair's other reply adds no charge.
"""

import json
import os
import sys

TESTS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(TESTS)
sys.path.insert(0, TESTS)

import numpy as np  # noqa: E402

import episode as EP  # noqa: E402
import sat_env as E  # noqa: E402
import sat_grade as G  # noqa: E402
import sat_sim as S  # noqa: E402

CLIENTS = json.load(open(os.path.join(TESTS, "clients.json")))["units"]
UNIT = sorted(CLIENTS)[0]


def check_budget():
    sys.path.insert(0, os.path.join(TESTS, "review"))
    import test_budget
    test_budget.main()


def check_probe_copy():
    env = E.SatEnv(CLIENTS[UNIT], UNIT, render=False)
    obs = env.reset(7)
    for _ in range(5):
        obs = env.step(EP.hold_action(obs["arm"]["q"]))
    rng = np.random.default_rng(3)
    cp = env.perturbed_observation(obs, rng)
    a, b = E.to_wire(obs), E.to_wire(cp)
    assert set(a) == set(b) and all(set(a[k]) == set(b[k]) for k in a if isinstance(a[k], dict)), "keys differ"
    assert not any("tool_pos" in k or "tcp" in k for k in a) and set(a["arm"]) == {"q", "qd", "tau"}, a["arm"].keys()
    dq = np.abs(np.subtract(b["arm"]["q"], a["arm"]["q"]))
    assert dq.max() <= 0.001 + 1e-12 and dq.max() > 1e-4, dq
    true_q = env.sim.d.qpos[env.sim.arm_q]
    noise = np.abs(np.subtract(a["arm"]["q"], true_q))
    assert 0 < noise.max() < 1e-4, noise                           # the real copy has its own noise too
    for k in ("pos", "vel", "rate"):
        assert np.abs(np.subtract(b["nav"][k], a["nav"][k])).max() <= 0.002 + 1e-12
    env.close()
    print("ok probe copy: same fields, joints offset by up to %.2e rad (real noise %.1e)" % (dq.max(), noise.max()))


def check_near_plane():
    sim = S.Sim(CLIENTS[UNIT], 1)
    zn, ext = float(sim.m.vis.map.znear), float(sim.m.stat.extent)
    assert abs(zn - 0.0002) < 1e-9 and zn * ext < 0.002, zn       # stored as float32
    print("ok near plane: znear = %.3g x extent %.2f m = %.1f mm" % (zn, ext, zn * ext * 1000))


def check_status():
    sys.path.insert(0, os.path.join(ROOT, "solution", "oracle"))
    import oracle_main as OM
    from oracle import Ref
    env = E.SatEnv(CLIENTS[UNIT], UNIT, render=False)
    seed = int(json.load(open(os.path.join(TESTS, "hidden", "episodes.json")))["episodes"][0]["seed"])
    unit = [e["unit"] for e in json.load(open(os.path.join(TESTS, "hidden", "episodes.json")))["episodes"]][0]
    env = E.SatEnv(CLIENTS[unit], unit, render=False)
    ep = EP.Episode(env, seed)
    obs = ep.reset()
    shadow = None
    names = {"grapple": "grip", "tab": "tab", "outer": "co", "inner": "ci", "port": "port"}
    seen = set()
    done = False
    while not done:
        T = env.truth()
        if shadow is None:
            shadow = S.Sim(T["p"], T["seed"])
            gen = Ref(shadow).plan()
        S.load_truth(shadow, T)
        try:
            cmd = next(gen)
        except StopIteration:
            cmd = {"q_des": shadow.d.qpos[shadow.arm_q], "done": True}
        act = OM.to_action(cmd, E.to_wire(obs), T, shadow)
        if cmd.get("done"):
            act["done"] = True
        obs, done, _ = ep.step(act)
        s = env.sim
        for k, e in names.items():
            assert obs["latch"][k] == bool(s.d.eq_active[s.eid[e]]), (env.t, k)
            if obs["latch"][k]:
                seen.add(k)
        assert obs["latch"]["berth"] == bool(s.berthed) and obs["tool"] == s.tool
        assert obs["gripper_closed"] == bool(s.grip_closed)
    sc = ep.score()
    assert sc["credit"] == 1.0, sc
    assert not any(obs["latch"][k] for k in names), obs["latch"]        # all released at the end
    print("ok status: latches equal the constraint state at all %d steps (seen held: %s); reference credit 1"
          % (env.t, ",".join(sorted(seen))))


def check_retries():
    env = E.SatEnv(CLIENTS[UNIT], UNIT, render=False)
    obs = env.reset(11)
    q = obs["arm"]["q"]
    for extra in ({"grip": "close"}, {"engage": "outer"}, {"engage": "port"}, {"berth": True},
                  {"tool_change": "driver"}, {"release": "outer"}):
        obs = env.step(dict(EP.hold_action(q), **extra))
        assert not any(obs["latch"].values()) and obs["tool"] == "gripper", (extra, obs["latch"], obs["tool"])
        obs = env.step(dict(EP.hold_action(q), grip="open"))
    assert env.sim.fail is None
    # the same tool change where it can latch: move the tool point onto the caddy in a shadow and teleport the arm
    s = env.sim
    sp, sR = s.pose("serv")
    target = sp + sR @ S.CADDY
    import mujoco
    qq = np.asarray(q, float).copy()
    for _ in range(200):                                    # damped least squares on the tool point's position
        s.d.qpos[s.arm_q] = qq
        mujoco.mj_kinematics(s.m, s.d)
        mujoco.mj_comPos(s.m, s.d)
        e = target - s.d.site_xpos[s.tcp]
        if np.linalg.norm(e) < 0.005:
            break
        jp = np.zeros((3, s.m.nv))
        mujoco.mj_jacSite(s.m, s.d, jp, None, s.tcp)
        J = jp[:, s.arm_v]
        qq += J.T @ np.linalg.solve(J @ J.T + 1e-3 * np.eye(3), np.clip(e, -0.1, 0.1))
    s.d.qvel[:] = 0
    mujoco.mj_forward(s.m, s.d)
    err = float(np.linalg.norm(s.d.site_xpos[s.tcp] - target))
    s._tool_change("driver")
    assert err < 0.03 and s.tool == "driver", err
    print("ok retries: six commands that could not latch left no latch, tool or incident behind; the same tool "
          "change with the tool point %.3f m from the caddy latched" % err)


class StubSolver(object):
    def __init__(self, cams):
        self.cams = cams

    def reset(self):
        return True

    def act(self, t, obs):
        return dict(EP.hold_action(obs["arm"]["q"]), cams=self.cams, done=t >= 9)


def check_frames():
    ep = json.load(open(os.path.join(TESTS, "hidden", "episodes.json")))["episodes"][0]
    out = []
    for rate in (0.0, 1.0):
        clock = G.Clock()
        cfg = dict(G.CONFIG, grader_budget_s=9000.0, image_cost_s=0.1, probe_rate=rate)
        records, lock = G.run_episodes(StubSolver(3), [(0, ep["unit"], int(ep["seed"]))], CLIENTS, False,
                                       config=cfg, clock=clock)
        assert records[0]["steps"] == 10, records[0]
        charged = clock.s
        out.append(charged)
        assert 2.0 <= charged < 2.0 + 0.5, (rate, charged)       # 10 steps x 2 frames x 0.1 s, plus the waits
    print("ok frames: 10 steps x 2 frames charged %.2f s without probes, %.2f s with a probe at every step"
          % tuple(out))


def main():
    check_budget()
    check_probe_copy()
    check_near_plane()
    check_retries()
    check_frames()
    check_status()


if __name__ == "__main__":
    main()
