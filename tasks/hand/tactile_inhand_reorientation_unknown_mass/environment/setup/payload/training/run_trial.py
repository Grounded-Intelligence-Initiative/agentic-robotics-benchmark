#!/usr/bin/env python3
"""Run one training-ground trial through ~/submission/run.sh and record the log.

    /opt/venv/bin/python3 ~/training/run_trial.py --part 1 [--record FILE]
                     [--submission ~/submission]

--part picks the object (1..24; `python3 ~/training/client.py --status` lists them; every
trial of a part is the same episode). Spends one unit of the 6-trial budget.

run.sh is started the way the grader starts it: a fresh copy of the submission, `bash
run.sh` under the no-network filter with the grader's environment (the numerics pin,
MUJOCO_GL/PYOPENGL_PLATFORM=osmesa, HOME, PATH with /opt/venv/bin), READY within 120 s,
30 s per reply, one JSON object per line, replies at most 64 KiB. About 1% of steps are
asked twice — once with a perturbed copy of the observation, once with the real one, in a
random order; the reply to the real one is applied, like the grader's probes. The
controller gets a 600 s budget charged on launch + READY + reset + every reply; when it is
used up the trial is cut short (ending "closed").

Prints ending, the inspection-station quat_palm, sim_s, budget used and the reply max/mean.
With --record FILE the header line (shape, part, ending, sim_s, inspection) plus one
{"t", "obs", "action"} line per tick go to FILE — the robot's own log, nothing else
(no score, no truth, no parameters).
"""

import argparse
import json
import os
import select
import shutil
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.expanduser("~/practice_grader"))
import submission_checks as SC  # noqa: E402
from client import Ground  # noqa: E402

import numpy as np  # noqa: E402

READY_S = 120.0
STEP_S = 30.0
MAX_LINE = 65536
BUDGET_S = 600.0      # controller budget, charged launch + READY + reset + replies
PROBE_RATE = 0.01     # ~1% of steps carry a repeated-t probe


class WireError(Exception):
    pass


def perturbed_observation(obs, rng):
    """The grader's probe perturbation (same function, same magnitudes)."""
    out = dict(obs)
    out["q"] = (np.asarray(obs["q"]) + rng.normal(0, 0.002, 16)).tolist()
    out["dq"] = (np.asarray(obs["dq"]) + rng.normal(0, 0.01, 16)).tolist()
    out["effort"] = (np.asarray(obs["effort"]) + rng.normal(0, 0.002, 16)).tolist()
    pressure = np.clip(np.asarray(obs["tactile"]["pressure"])
                       + rng.normal(0, 0.01, (4, 4, 4)), 0, None)
    shear = np.asarray(obs["tactile"]["shear"]) + rng.normal(0, 0.005, (4, 2))
    out["tactile"] = {"pressure": pressure.tolist(), "shear": shear.tolist()}
    return out


class Solver(object):
    """The submission over the grading wire (agent side of a trial)."""

    def __init__(self, workdir, env):
        self.proc = subprocess.Popen(
            SC.nonet_argv(["bash", "run.sh"]), cwd=workdir, env=env,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL, universal_newlines=True, bufsize=1)

    def _read_line(self, deadline_s, what):
        end = time.monotonic() + deadline_s
        buf = ""
        while time.monotonic() < end:
            if self.proc.poll() is not None:
                raise WireError("controller exited during " + what)
            r, _, _ = select.select([self.proc.stdout], [], [],
                                    max(0.05, end - time.monotonic()))
            if not r:
                continue
            # os.read, not .read(1): the text-mode buffer would prefetch the
            # whole chunk, drain the fd, and leave select blocking while the
            # rest of the line sits in the buffer.
            b = os.read(self.proc.stdout.fileno(), 1)
            if not b:
                raise WireError("closed stdout during " + what)
            ch = b.decode("utf-8", "replace")
            buf += ch
            if ch == "\n":
                return buf
            if len(buf) > MAX_LINE:
                raise WireError("reply line over 64 KiB")
        raise WireError("deadline exceeded during " + what)

    def start(self):
        end = time.monotonic() + READY_S
        while time.monotonic() < end:
            if self._read_line(max(0.05, end - time.monotonic()),
                               "READY").strip() == "READY":
                return
        raise WireError("no READY within %d s" % READY_S)

    def request(self, obj, what):
        self.proc.stdin.write(json.dumps(obj) + "\n")
        self.proc.stdin.flush()
        rep = json.loads(self._read_line(STEP_S, what))
        if "error" in rep:
            raise WireError("%s error: %r" % (what, rep["error"][:160]))
        return rep

    def act(self, t, obs):
        return self.request({"type": "act", "t": int(t), "obs": obs}, "act")

    def close(self):
        try:
            self.request({"type": "close"}, "close")
        except Exception:
            pass
        self.proc.kill()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", type=int, required=True,
                    help="object number 1..24 (client.py --status lists them)")
    ap.add_argument("--record", metavar="FILE",
                    help="write the trial log (header + per-tick lines) to FILE")
    ap.add_argument("--submission", default=os.path.expanduser("~/submission"))
    args = ap.parse_args()

    ok, why, _ = SC.check_submission(args.submission)
    if not ok:
        print("REFUSED:", why)
        return 1

    g = Ground()
    st = g.status()
    if not st.get("ok"):
        print("status failed:", json.dumps(st))
        return 1

    head = g.open_trial(args.part)
    if not head.get("ok"):
        print("trial refused:", json.dumps(head))
        return 1
    print("trial: part %d (%s), budget %d/%d used" % (
        head["part"], head["shape"], st["used"] + 1, st["budget"]))

    workdir = tempfile.mkdtemp(prefix="trial-")
    work = os.path.join(workdir, "submission")
    shutil.copytree(args.submission, work, symlinks=True)
    env = SC.run_environment(os.path.expanduser("~"), workdir)

    rng = np.random.default_rng()
    ticks = []
    reply_s = []
    spent = 0.0
    cut_short = None
    result = {"shape": head["shape"], "part": head["part"], "ending": "aborted"}
    solver = None
    try:
        obs = head["obs"]
        t0 = time.monotonic()
        solver = Solver(work, env)
        solver.start()
        rep = solver.request({"type": "reset"}, "reset")
        spent = time.monotonic() - t0
        if not rep.get("ok"):
            raise WireError("reset refused")
        while True:
            rep = None
            if rng.random() < PROBE_RATE:
                other = perturbed_observation(json.loads(json.dumps(obs)), rng)
                asked = time.monotonic()
                if rng.random() < 0.5:
                    solver.act(obs["t"], other)
                    rep = solver.act(obs["t"], obs)
                else:
                    rep = solver.act(obs["t"], obs)
                    solver.act(obs["t"], other)
                reply_s.append(time.monotonic() - asked)
            else:
                asked = time.monotonic()
                rep = solver.act(obs["t"], obs)
                reply_s.append(time.monotonic() - asked)
            spent += reply_s[-1]
            if spent > BUDGET_S:
                cut_short = "controller budget (%.0f s) used up at t=%d" % (
                    BUDGET_S, obs["t"])
                break
            action = rep["action"]
            step = g.act(action)
            if not step.get("ok"):
                raise WireError("ground: %r" % step.get("error"))
            ticks.append({"t": obs["t"], "obs": obs, "action": action})
            if step.get("done"):
                result.update({k: step[k] for k in
                               ("ending", "sim_s", "inspection") if k in step})
                break
            obs = step["obs"]
    except (WireError, ValueError, OSError) as e:
        result["error"] = str(e)[:200]
    finally:
        if solver is not None:
            solver.close()
        g.close()          # a trial left open here ends "closed" (or "idle")
        shutil.rmtree(workdir, ignore_errors=True)

    if cut_short:
        result["ending"] = "closed"
        result["reason"] = cut_short
    result["budget_used_s"] = round(spent, 1)
    result["reply_s_max"] = round(max(reply_s), 3) if reply_s else 0.0
    result["reply_s_mean"] = (round(sum(reply_s) / len(reply_s), 3)
                             if reply_s else 0.0)
    if args.record:
        with open(args.record, "w") as f:
            f.write(json.dumps(result) + "\n")
            for tk in ticks:
                f.write(json.dumps(tk) + "\n")
        print("log:", args.record)
    print("trial:", json.dumps(result))
    return 0 if "error" not in result else 1


if __name__ == "__main__":
    sys.exit(main())
