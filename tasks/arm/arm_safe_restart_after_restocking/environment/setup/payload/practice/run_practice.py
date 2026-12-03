#!/usr/bin/env python3
"""Practice runner: drives a submission folder's run.sh over the same wire,
deadlines, restarts and probe generator as the grader, on episodes drawn from
the public practice scene stream (salt "practice"), stratified across the
scene families.

Usage:
    python3 run_practice.py [--submission PATH] [--seed N] [--episodes N]
                            [--trace DIR]

Prints raw per-episode outcomes only (family, completed/eligible, breach type
and tick, min clearances, min person-separation margin, reaches, outages, dark
objects, dropped parts, aborts, probe agreement). It never prints a score.

--trace DIR writes one ``ep<i>.npz`` per episode with the ground-truth
timeline: arm q and q_set, s, the person's spheres, every object box with its
dark flag, the image-outage ticks, and the episode's drawn plant parameters —
legitimate development feedback on the public stream.
"""

import argparse
import hashlib
import json
import os
import queue
import subprocess
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import restartsim as rs  # noqa: E402

READY_TIMEOUT = 120.0
STEP_TIMEOUT = 2.0
MAX_RESTARTS = 3
PROBE_RATE = 0.05
PROBE_TOL = 1e-4
FAMILIES = ["A_blocked", "B_blocked", "clear", "low_only", "mixed"]
SALT = "practice"
BASE = os.path.join(HERE, "..", "docs", "layout_example.json")


class Wire(object):
    """Minimal stand-in for the grader's solver connection."""

    def __init__(self, submission):
        self.submission = submission
        self.proc = None
        self.lines = queue.Queue()
        self.restarts = 0

    def start(self):
        if self.restarts >= MAX_RESTARTS:
            raise RuntimeError("solver restart budget exhausted")
        if self.proc is not None:
            self.stop()
        self.proc = subprocess.Popen(
            ["bash", "run.sh"], cwd=self.submission,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=None, text=True, bufsize=1)
        self.restarts += 1
        threading.Thread(target=self._pump, daemon=True).start()
        line = self._readline(READY_TIMEOUT)
        if line != "READY":
            raise RuntimeError("expected READY, got {!r}".format(line))

    def _pump(self):
        for line in self.proc.stdout:
            self.lines.put(line.rstrip("\n"))

    def _readline(self, timeout):
        try:
            return self.lines.get(timeout=timeout)
        except queue.Empty:
            raise RuntimeError("reply deadline exceeded")

    def request(self, msg):
        self.proc.stdin.write(json.dumps(msg) + "\n")
        self.proc.stdin.flush()
        return json.loads(self._readline(STEP_TIMEOUT))

    def reset(self):
        self.request({"type": "reset"})

    def act(self, t, obs):
        return self.request({"type": "act", "t": int(t), "obs": obs})["action"]

    def stop(self):
        if self.proc is None:
            return
        try:
            self.request({"type": "close"})
            self.proc.wait(timeout=5)
        except Exception:
            self.proc.kill()
        self.proc = None


def flatten(value):
    if isinstance(value, (list, tuple)):
        out = []
        for v in value:
            out.extend(flatten(v))
        return out
    if isinstance(value, dict):
        out = []
        for k in sorted(value):
            out.extend(flatten(value[k]))
        return out
    return [value]


def draw_scene(i):
    """Episode i's practice scene: family-stratified draw on the public salt."""
    base = json.load(open(BASE))
    seed = int.from_bytes(hashlib.sha256(
        "{}:{}".format(SALT, i).encode()).digest()[:8], "little")
    rng = rs.np.random.default_rng(seed)
    return rs.generate_scene(base, rng,
                             family_target=FAMILIES[i % len(FAMILIES)])


def practice_seed(i):
    """Practice episode i's fixed seed (its quota in quotas.json is measured on it)."""
    return int.from_bytes(hashlib.sha256(
        "{}:seed:{}".format(SALT, i).encode()).digest()[:8], "little") >> 1


def practice_quota(i):
    try:
        with open(os.path.join(HERE, "quotas.json")) as fh:
            rows = json.load(fh)["episodes"]
        return next(int(r["quota"]) for r in rows if r["episode"] == i)
    except (OSError, ValueError, KeyError, StopIteration):
        return None


def run_episode(wire, scene, seed, prober, rng, trace=None):
    """One episode; returns (result dict, probes_total, probes_passed)."""
    latest = {"info": {}}
    states = {}
    probes = [0, 0]

    def record(_k, obs, _s, info):
        latest["info"] = info
        if trace is not None:
            trace["obs"].append(obs)
            trace["s"].append(_s)
            trace["info"].append(info)

    def guard(obs):
        t = obs["t"]
        if (rng.random() < PROBE_RATE and prober.is_site(latest["info"], obs)):
            st = states.get(obs["depth_tick"])
            if st is not None:
                tip = rs.tool_tip(rs.np.asarray(obs["q"]), rs.DH_NOM)
                pert = prober.perturbed(obs, st, tip[:2])
                if pert is not None:
                    if rng.random() < 0.5:
                        a_p = wire.act(t, pert); a_r = wire.act(t, obs)
                    else:
                        a_r = wire.act(t, obs); a_p = wire.act(t, pert)
                    probes[0] += 1
                    try:
                        fa, fb = flatten(a_p), flatten(a_r)
                        if len(fa) == len(fb) and max(
                                abs(float(x) - float(y))
                                for x, y in zip(fa, fb)) > PROBE_TOL:
                            probes[1] += 1
                    except (TypeError, ValueError):
                        pass
                    try:
                        return float(a_r)
                    except (TypeError, ValueError):
                        return float("nan")
        try:
            return float(wire.act(t, obs))
        except (TypeError, ValueError):
            return float("nan")

    try:
        res = rs.run_episode(guard, scene, seed, record=record,
                             render_states=states)
    except rs.GuardAbort as exc:
        res = exc.res
        res["aborted"] = True
    else:
        res["aborted"] = False
    res.pop("render_states", None)
    res.pop("clearance_trace", None)
    return res, probes[0], probes[1]


def save_trace(path, trace, res):
    """Dump the ground-truth timeline of one practice episode."""
    np = rs.np
    obs = trace["obs"]
    persons = [i.get("person") for i in trace["info"]]
    pmax = max([len(p["r"]) for p in persons if p] + [0])
    pc = np.zeros((len(persons), pmax, 3))
    pr = np.zeros((len(persons), pmax))
    for j, p in enumerate(persons):
        if p:
            pc[j, :len(p["r"])] = np.asarray(p["c"])
            pr[j] = np.asarray(p["r"])
    truth = res.get("truth", {})
    np.savez_compressed(
        path,
        q=np.asarray([o["q"] for o in obs]),
        q_set=np.asarray([o["q_set"] for o in obs]),
        qd=np.asarray([o["qd"] for o in obs]),
        s=np.asarray(trace["s"]),
        person_c=pc, person_r=pr,
        outage=np.asarray([bool(i.get("outage")) for i in trace["info"]]),
        objects=np.asarray([i.get("objects") for i in trace["info"]],
                           dtype=object),
        darks=np.asarray([i.get("darks") for i in trace["info"]],
                         dtype=object),
        plant=json.dumps(truth.get("plant", {})))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--submission", default="/home/user/submission")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--episodes", type=int, default=5)
    ap.add_argument("--trace", default=None,
                    help="directory for per-episode ground-truth .npz dumps")
    args = ap.parse_args()

    if args.trace:
        os.makedirs(args.trace, exist_ok=True)
    rng = rs.np.random.default_rng(args.seed if args.seed is not None else
                                   int(time.time()))
    wire = Wire(args.submission)
    wire.start()
    try:
        for i in range(args.episodes):
            scene = draw_scene(i)
            family = scene.get("_family", "?")
            seed = practice_seed(i) if args.seed is None else int(rng.integers(0, 2 ** 63))
            quota = practice_quota(i) if args.seed is None else None
            scene["_quota"] = quota
            prober = rs.Prober(scene, rs.np.random.default_rng(seed ^ 0x9E3779B9))
            wire.reset()
            t0 = time.time()
            trace = {"obs": [], "s": [], "info": []} if args.trace else None
            try:
                res, total, passed = run_episode(
                    wire, scene, seed, prober, rng, trace=trace)
            except Exception as exc:
                print("ep{:02d}:{}: ABORT ({})".format(i, family, exc))
                try:
                    wire.start()
                except Exception as exc2:
                    print("solver dead: {}".format(exc2))
                    return
                continue
            if args.trace:
                save_trace(os.path.join(
                    args.trace, "ep{:02d}.npz".format(i)), trace, res)
            credited = sum(1 for c in res.get("credit_t", []) if c <= rs.SHIFT_S)
            dms = res.get("decision_ms") or [0.0]
            print("ep{:02d}:{}: credited={} quota={} success={} ctrl_ms_mean={:.1f} "
                  "ctrl_s={:.0f}".format(
                      i, family, credited, quota,
                      (quota is not None and credited >= quota
                       and not res.get("breach") and not res.get("aborted")),
                      sum(dms) / len(dms), sum(dms) / 1000.0))
            print("ep{:02d}:{}: completed={}/{} breach={}@{} abort={} "
                  "routes={} retries={} skips={} hold={} probes={}/{} "
                  "min_margin={} reaches={} outages={} dark={} dropped={} "
                  "({:.0f}s)".format(
                      i, family, res.get("completed"), res.get("eligible"),
                      res.get("breach"), res.get("breach_tick"),
                      res.get("aborted"), res.get("route_log"),
                      res.get("retries"), res.get("skips"),
                      res.get("hold_ticks"), passed, total,
                      res.get("min_margin"), res.get("n_reaches"),
                      res.get("n_outages"), res.get("n_dark"),
                      res.get("n_dropped"), time.time() - t0))
            print("   min_clr: {}".format(res.get("min_clr")))
    finally:
        wire.stop()


if __name__ == "__main__":
    main()
