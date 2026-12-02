"""satellite_servicing_refuel: an episode, its end and its credit.

An episode is one servicing job on one client: capture it, berth it, open the flap, remove both caps, transfer,
re-cap both. It ends at the first of:
- an action with "done": true (after that step);
- an incident (sat_sim.Sim.fail: the ring overloaded, a strike, the flap torn, a cap's stem sheared or its thread
  stripped, the seal side-loaded, the client lost);
- EPISODE_STEPS control steps (the job's time limit);
- an unstable simulation.

The credit is all or nothing: 1 when the episode ended by "done" and, at that moment, no incident happened, both
caps are re-installed (inner and outer), each seated at no less than 0.9 of its stated torque, and the transfer ran
for its stated time; else 0. An untouched run scores 0 (the client tumbles past; the time runs out).
"""

import sat_sim as S

EPISODE_STEPS = 30000           # 50 simulated minutes


class Episode:
    def __init__(self, env, seed):
        self.env, self.seed = env, seed

    def reset(self):
        self.done = False
        self.end = None
        return self.env.reset(self.seed)

    def step(self, action):
        obs = self.env.step(action)
        s = self.env.sim
        if self.env.unstable():
            self.done, self.end = True, "unstable"
        elif s.fail:
            self.done, self.end = True, "incident"
        elif self.env.done_flag:
            self.done, self.end = True, "done"
        elif self.env.t >= EPISODE_STEPS:
            self.done, self.end = True, "time"
        return obs, self.done, {}

    def score(self):
        env, s = self.env, self.env.sim
        unstable = env.unstable()
        ok, why = s.outcome()
        good = bool(ok and not unstable and self.end == "done")
        caps = {c: {"state": s.cap[c]["state"], "seat_torque": s.cap[c]["seat_torque"],
                    "damage": round(float(s.cap[c]["dmg"]), 4)} for c in ("co", "ci")}
        return {"credit": 1.0 if good else 0.0, "end": self.end, "outcome": why, "steps": int(env.t),
                "unstable": unstable, "incident": s.fail, "grappled": any(e[0] == "grappled" for e in s.events),
                "berthed": bool(s.berthed), "flap_open": bool(s.flap["open"]),
                "caps_removed": sum(1 for c in ("co", "ci") if s.cap[c]["removed"]),
                "caps_reinstalled": sum(1 for c in ("co", "ci") if s.cap[c]["state"] == "reinstalled"),
                "transferred_s": round(float(s.fill_done), 1), "caps": caps,
                "forms": {c: s.p[c]["form"] for c in ("co", "ci")},
                "events": [[str(x) for x in e] for e in s.events[-40:]]}


def hold_action(q):
    return {"q": [float(x) for x in q], "thrust": [0.0] * 6, "cams": 0}
