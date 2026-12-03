"""ROV seabed artefact excavation: an episode, its end and its credit.

An episode is one work order at one site: recover every listed find intact into the skid basket. It ends at the
first of:
- an action with "done": true (after that step);
- an incident (rov_sim.World.lost: the vehicle or an arm struck the grid frame, the tether's reach exceeded, the
  battery ran out);
- EPISODE_STEPS control steps (the dive's time limit);
- an unstable simulation.

The credit is all or nothing: 1 when the episode ended by "done" and, at that moment, every listed find is intact,
lies in the skid basket (its centre inside the basket's inner box, released) and no incident happened; else 0. An
untouched run scores 0 (the finds stay in the silt; the dive runs out of time).
"""

import rov_sim as S

EPISODE_STEPS = 12000           # 20 simulated minutes


class Episode:
    def __init__(self, env, seed):
        self.env, self.seed = env, seed

    def reset(self):
        self.done = False
        self.end = None
        return self.env.reset(self.seed)

    def step(self, action):
        obs = self.env.step(action)
        w = self.env.w
        if self.env.unstable():
            self.done, self.end = True, "unstable"
        elif w.lost:
            self.done, self.end = True, "incident"
        elif self.env.done_flag:
            self.done, self.end = True, "done"
        elif self.env.t >= EPISODE_STEPS:
            self.done, self.end = True, "time"
        return obs, self.done, {}

    def score(self):
        env, w = self.env, self.env.w
        unstable = env.unstable()
        st = w.status()
        finds = st["finds"]
        ok = (not unstable and st["lost"] is None and self.end == "done"
              and all(f["intact"] and f["in_basket"] for f in finds))
        return {"credit": 1.0 if ok else 0.0, "end": self.end, "steps": int(env.t), "unstable": unstable,
                "incident": st["lost"], "n_finds": len(finds),
                "recovered": sum(1 for f in finds if f["intact"] and f["in_basket"]),
                "fractured": sum(1 for f in finds if not f["intact"]),
                "finds": [{"id": f["id"], "intact": f["intact"], "in_basket": f["in_basket"], "broken": f["broken"],
                           "pulls": f["pulls"]} for f in finds],
                "events": [[int(t), str(m)] for t, m in w.events[-40:]]}


def hold_action():
    return {"thr": [0.0] * 6, "d": {"cart": [0.0] * 6}, "g": {"cart": [0.0] * 6}, "pump": 0.0, "grip": -1.0,
            "clamp": 0, "lamp": 0.5, "cams": 0}
