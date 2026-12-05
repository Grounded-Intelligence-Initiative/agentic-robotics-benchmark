"""The grader of toy_car_assembly_from_manual. Runs as root in a separate verifier sandbox, after the agent is gone.

closed_loop: this process owns the cell (toycar_env.py and toycar_manual.py beside this file). It drives the agent's
controller (`/home/user/submission/run.sh`, run at the agent's UID by robotics_grader.Solver) step by step on hidden
seeds.

Per episode: the seed draws a car of the toy family (toycar_env.sample_kit) and renders its picture manual
(toycar_manual.render_manual), which the controller receives with the observation at t = 0 and never again; the
car's parts and the sibling sets lie at fresh random poses, the stand and the overview camera are moved; the
controller builds. The car's numbers exist only in this process. The episode ends when every mate is filled, after MAX_STEPS steps, when the controller's thinking time
for the episode runs out, or when the controller aborts (crash, missed deadline, malformed action). Then:

    episode score = 0.8 * (mates filled by the kit's own part) / 8 + 0.2 * (all 8 mates hold kit parts and the car
                    passes the roll test)

The roll test sets whatever latched on the stand onto a clean table and pushes it (toycar_env.roll_test). The
metric `assembly_score` is the mean over the episodes; the reward is the kit's ratio against the reference
controller's own measured value (tests/anchor.json).

Before anything is graded:
  * numerics: tests/numerics_check.py (a short scripted run of the cell and a set of NumPy and SciPy results from a
    Python started as the controller is) must reproduce tests/numerics.json, or the run is a task error. The image's
    .pth pins OpenBLAS's kernels and threads and takes NumPy's AVX-512 loops out (environment/Dockerfile), so that
    the cell and a controller compute the same on every grading host.
  * network: the controller is started through nonet_exec.py (a seccomp filter under which only AF_UNIX sockets can
    be made, inherited by everything it starts; then the agent's account, the environment PATH, HOME and LANG only).
    A start-up self-test runs a probe through the same launcher; if the probe can make an internet socket, or the
    launcher does not work, nothing is graded (a task error): the instruction promises the controller no network.

Wall clock (tests/grader_config.json): the grader checks `wall_cap_s` between steps, counted from its start. When it
is reached, the episode in progress ends at that step and is scored as built (its mates and the roll test), like an
episode whose steps ran out; the episodes not started score 0, and the verdict names the interrupted episode
(`wall_cap_reached`, its line in the diagnostic). `hard_cap_s` is the kit's backstop (VerifierDeadline) for a grader
that is itself stuck: it writes the verdict from the finished episodes and records the one in progress unscored.
Sizing, from the costs measured on a 4-CPU host (review of PR #226: the grader's step 23-39 ms, a reset 2.2-2.6 s, a
reference episode run to its 3000 steps 104-114 s of grading): a controller that uses its whole 600 s in each of the
six episodes, over-runs each by one 30 s request and uses all three restarts (120 s each) costs 4140 s; the grader's
own work for six 3000-step episodes about 720 s here. 9000 s therefore binds only on a host that does the grader's
work about 6.5 times slower than that one; [verifier] timeout_sec (task.toml) sits above `hard_cap_s`.
"""

import json
import math
import os
import pwd
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import numpy as np  # noqa: E402

from robotics_grader import (  # noqa: E402
    ProbeLock,
    Solver,
    SolverAborted,
    SolverMissing,
    VerifierDeadline,
    ratio_rewards,
    read_anchor,
    seed_rng,
    stage_config,
    write_verdict,
    zero_verdict,
)
from robotics_grader.stage import agent_user, fail, secure_exec_path  # noqa: E402

import toycar_env as E  # noqa: E402

NONET = os.path.join(HERE, "nonet_exec.py")
NUMERICS = os.path.join(HERE, "numerics_check.py")
NUMERICS_REF = os.path.join(HERE, "numerics.json")
NUMERICS_TIMEOUT_S = 900


def canonical(action):
    """The solver's action as six finite floats, or a protocol error (the episode aborts)."""
    if not isinstance(action, (list, tuple)) or len(action) != 6:
        raise SolverAborted("malformed action: {!r}".format(action)[:160])
    out = []
    for v in action:
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise SolverAborted("malformed action: {!r}".format(action)[:160])
        try:
            v = float(v)
        except OverflowError:                              # an integer too large for a float
            raise SolverAborted("non-finite or huge action value")
        if not math.isfinite(v) or abs(v) > 1e3:
            raise SolverAborted("non-finite or huge action value")
        out.append(v)
    return out


def episode_score(credit, rolls):
    """0.8 for the mates (by kit parts), 0.2 for the roll test of the manual's car: every mate holds a kit part and
    the car rolls."""
    return 0.8 * credit / 8.0 + 0.2 * (1.0 if (rolls and credit == 8) else 0.0)


class Grader(object):
    def __init__(self, config, rng):
        self.config = config
        self.rng = rng
        self.lock = ProbeLock(rng, rate=config.get("probe_rate", 0.01),
                              pass_fraction=config.get("probe_pass_fraction", 0.3), canonical=canonical)
        self.results = []
        self.aborted = 0
        self.timed_out = 0
        self.cut = None                # (episode, step) where the wall-clock cap ended the run
        self.current = None            # the episode in progress: {"ep", "t", "env"}

    def measured(self, episodes):
        """Mean episode score, an unplayed episode counting 0."""
        scores = [r["score"] for r in self.results]
        scores += [0.0] * (episodes - len(scores))
        return sum(scores) / float(episodes)

    def run(self, solver, episodes, wall_deadline):
        env = E.ToyCarEnv()                                # a car of the family per episode, drawn from its seed
        budget = float(self.config.get("controller_budget_s", 600))
        for ep in range(episodes):
            if time.monotonic() >= wall_deadline:
                self.cut = (ep, None)
                print("[grader] wall-clock cap reached before episode {}".format(ep), file=sys.stderr, flush=True)
                break
            prng = np.random.default_rng(self.rng.seed(bits=63))
            for _draw in range(20):
                seed = self.rng.seed(bits=64)
                try:
                    obs = env.reset(seed)
                    break
                except E.EnvError as exc:              # a layout that does not fit: draw another seed
                    print("[grader] redrawing a seed: {}".format(exc), file=sys.stderr, flush=True)
            else:
                raise RuntimeError("no episode could be laid out")
            used = 0.0
            how = "built"
            self.current = {"ep": ep, "t": 0, "env": env}
            try:
                solver.reset()
                t = 0
                while True:
                    self.current["t"] = t
                    wire = E.to_wire(obs)
                    t0 = time.monotonic()
                    if self.lock.due():
                        pert = E.to_wire(env.perturbed_observation(obs, prng))
                        action = self.lock.probe(solver, t, wire, perturbed=pert)
                    else:
                        action = solver.act(t, wire)
                    used += time.monotonic() - t0
                    obs, done, _info = env.step(canonical(action))
                    t += 1
                    if done:
                        break
                    if used > budget:
                        how = "thinking time used up"
                        self.timed_out += 1
                        break
                    if time.monotonic() >= wall_deadline:
                        how = "wall-clock cap reached at step {}".format(t)
                        self.cut = (ep, t)
                        break
            except SolverAborted as exc:
                self.aborted += 1
                how = "aborted: {}".format(exc)[:200]
            credit = env.credit()
            roll = env.roll_test()
            score = episode_score(credit, roll["rolls"])
            self.results.append({"score": score, "credit": credit, "rolls": bool(roll["rolls"] and credit == 8),
                                 "car_rolls": bool(roll["rolls"]), "steps": env.t,
                                 "how": how, "fault": env.fault, "damaged": len(getattr(env, "damaged", ()))})
            self.current = None
            print("[grader] episode {}: {} mates by kit parts, rolls={} ({}), steps={}, {}, score={:.3f}".format(
                ep, credit, roll["rolls"], roll.get("reason", ""), env.t, how, score), file=sys.stderr, flush=True)
            if self.cut is not None:
                break
        env.close()

    def in_progress(self):
        """The episode running when the kit's hard deadline fired, for the record (it is not scored)."""
        cur = self.current
        if cur is None:
            return None
        try:
            credit = cur["env"].credit()
        except Exception:  # noqa: BLE001 - a record only; the grading thread may be inside the simulation
            credit = None
        return "episode {}: interrupted by the hard deadline at step {}, {} mates by kit parts (not scored)".format(
            cur["ep"], cur["t"], credit)


def agent_ids():
    pw = pwd.getpwnam(agent_user())
    return pw.pw_uid, pw.pw_gid


class NoNetSolver(Solver):
    """The kit Solver, started through nonet_exec.py: the agent's account, a seccomp filter that allows only AF_UNIX
    sockets (inherited by everything run.sh starts), the environment PATH, HOME and LANG only. The kit still runs it
    at the lowest CPU priority (its spawn thread is at nice 19) and in its own process group."""

    def _spawn(self):
        secure_exec_path()               # nothing agent-writable ahead of root's tools, before every start
        uid, gid = agent_ids()
        cmd = [sys.executable, "-I", NONET, "--uid", str(uid), "--gid", str(gid), "--cwd", self.submission,
               "--", "bash", self.entry]
        try:
            return subprocess.Popen(cmd, cwd=self.submission, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                    stderr=subprocess.DEVNULL, universal_newlines=True, bufsize=1,
                                    start_new_session=True, env={"PATH": "/usr/bin:/bin"})
        except OSError as exc:
            raise SolverAborted("solver could not be started: {}".format(exc))


def egress_self_test(uid, gid):
    """True if a probe started through the launcher, as the agent, can make an AF_UNIX socket and no internet one."""
    probe = ("import socket,sys\n"
             "bad=0\n"
             "for fam in (socket.AF_INET, socket.AF_INET6, 40):\n"
             "    try:\n"
             "        socket.socket(fam, socket.SOCK_STREAM).close(); bad=1\n"
             "    except OSError:\n"
             "        pass\n"
             "try:\n"
             "    socket.socket(socket.AF_UNIX, socket.SOCK_STREAM).close()\n"
             "except OSError:\n"
             "    bad=1\n"
             "sys.exit(3 if bad else 0)\n")
    try:
        r = subprocess.run([sys.executable, "-I", NONET, "--uid", str(uid), "--gid", str(gid), "--cwd", "/",
                            "--", sys.executable, "-I", "-c", probe],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=120,
                           env={"PATH": "/usr/bin:/bin"})
        return r.returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def check_numerics():
    """Run numerics_check.py in a fresh interpreter and compare its fingerprint with tests/numerics.json. A machine
    that does not reproduce it would run the cell, or a controller's own arithmetic, along another trajectory, so it
    must not grade: a task error that names the part that differs."""
    with open(NUMERICS_REF) as fh:
        want = json.load(fh)["fingerprint"]
    try:
        proc = subprocess.run([sys.executable, "-I", NUMERICS], cwd=HERE, stdout=subprocess.PIPE,
                              stderr=subprocess.DEVNULL, timeout=NUMERICS_TIMEOUT_S, env=dict(os.environ))
        report = json.loads(proc.stdout.decode("utf-8", "replace").strip().splitlines()[-1])
        got = str(report["fingerprint"])
    except (OSError, subprocess.SubprocessError, ValueError, KeyError, IndexError) as exc:
        fail("the numerics check did not run: {}: {}".format(type(exc).__name__, str(exc)[:200]))
    if got != want:
        fail("this machine does not reproduce the recorded numerics (tests/numerics.json): got {}, recorded {}; "
             "differs: {}. Grading here would run the cell and the controller along other trajectories".format(
                 got[:16], want[:16], ",".join(report.get("differs", [])) or "?"))


def main():
    t_start = time.monotonic()
    config = stage_config()
    rng = seed_rng()
    anchor, meta = read_anchor()
    episodes = int(config.get("episodes", 6))
    cap = config.get("scoring_cap", 1.5)
    full_at = meta.get("full_at", 1.0)
    wall_cap = float(config.get("wall_cap_s", 9000))
    hard_cap = float(config.get("hard_cap_s", 10200))
    grader = Grader(config, rng)

    check_numerics()                     # a task error on a machine that computes differently
    uid, gid = agent_ids()
    if not egress_self_test(uid, gid):   # fail closed: the instruction promises the controller no network
        fail("the controller's network filter (nonet_exec.py) did not pass its self-test; nothing is graded")
    print("[grader] numerics reproduced; network filter self-test passed", file=sys.stderr, flush=True)

    def verdict(note, hard=False):
        measured = grader.measured(episodes)
        extra = dict(grader.lock.rewards(), episodes_aborted=grader.aborted, episodes_timed_out=grader.timed_out,
                     episodes_played=len(grader.results),
                     mates_by_kit_parts=sum(r["credit"] for r in grader.results),
                     cars_that_roll=sum(1 for r in grader.results if r["rolls"]),
                     parts_damaged=sum(r.get("damaged", 0) for r in grader.results),
                     wall_cap_reached=1.0 if grader.cut is not None else 0.0,
                     hard_deadline_reached=1.0 if hard else 0.0, numerics_ok=1.0, egress_guard_seccomp=1.0)
        v = ratio_rewards(measured, anchor, cap=cap, higher_is_better=True, metric_name="assembly_score",
                          locks_ok=grader.lock.ok, extra=extra, full_at=full_at)
        lines = ["episode {}: {}".format(i, r) for i, r in enumerate(grader.results)]
        pending = grader.in_progress() if hard else None
        if pending:
            lines.append(pending)
        v["diagnostic"] = "{}; assembly_score={:.4f}\n{}".format(note, measured, "\n".join(lines))
        return v

    def expire(elapsed):
        write_verdict(verdict("the grader's hard deadline reached after {:.0f} s".format(elapsed), hard=True))

    with VerifierDeadline(max(1.0, hard_cap - (time.monotonic() - t_start)), expire):
        try:
            solver = NoNetSolver(step_timeout=config.get("step_timeout_s", 30))
        except (SolverMissing, SolverAborted) as exc:
            write_verdict(zero_verdict(reason=str(exc), anchored=anchor is not None))
            return
        try:
            grader.run(solver, episodes, t_start + wall_cap)
        finally:
            solver.close()
        if grader.cut is not None:
            ep, step = grader.cut
            note = ("wall-clock cap ({:.0f} s) reached {}; the episode in progress was scored as built, the {} episode(s) "
                    "not started score 0".format(wall_cap, "before episode {}".format(ep) if step is None
                                             else "in episode {} at step {}".format(ep, step),
                                             episodes - len(grader.results)))
        else:
            note = "all episodes played"
        v = verdict(note)
    write_verdict(v)
    print("[grader] assembly_score={:.4f} anchor={} reward={:.3f} lock={}".format(
        grader.measured(episodes), anchor, v["rewards"]["reward"], grader.lock.ok), file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
