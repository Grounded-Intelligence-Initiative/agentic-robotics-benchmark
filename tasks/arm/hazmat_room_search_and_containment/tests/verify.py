"""The grader. Runs as ROOT in the verify stage, after the agent is gone.

Pattern: closed_loop. The grader owns the live range (lab_sim.py: the lab, its furniture
and drawers, the packages, the latch, the vessels and what a package is lost by, which the
agent never had; the cart in it is cart_model.py on arm_model.py, byte-identical to the
agent's copies) and drives the agent's controller step by step over the kit's wire
(`robotics_grader.Solver`, at the agent's UID). Every scored episode is a new lab, set of packages
and set of limits, drawn from a 64-bit seed that exists only in this process.

An episode is all or nothing: it is won when every package ends secured in a shut vessel
and the lab is left as it was (drawers shut, stools and chairs in place); a package that was
spilled (tilt, shock or countdown) cannot be undone. The metric is the fraction of episodes won,
`containment_rate`: an outcome on a positive scale, direction higher.

What keeps the number honest:
* tests/ is absent from the sandbox while the agent works; the seeds never touch disk;
* the controller cannot read this process, and nothing it prints is an input to the score:
  an episode's outcome is read from this process's own simulator state;
* the controller has no network while it is graded either: `run.sh` is started through
  nonet_exec.py (a seccomp filter under which only AF_UNIX sockets can be made, at the
  agent's UID, with PATH, HOME and LANG only), after a self-test that a probe started the
  same way cannot open an internet socket. Where the filter cannot be installed, the grader
  watches the agent account's sockets instead and scores 0 if one reaches past loopback;
* a probed step is asked twice with the same `t` (the real observation and a copy whose
  joint and cart readings are shifted, in a hidden order) and only the real reply is applied;
  a step whose observation carries a picture is never probed;
* an episode that aborts (crash, missed deadline, malformed action) counts as not contained:
  never dropped, so giving up on a package never beats trying.

Time. The controller has a budget of its own time for the whole run (grader_config.json
`controller_budget_s`): what the grader waits for READY and for every reply (from the moment
it starts to write a request until the reply has been read), plus a fixed price
(`picture_price_s`) for every picture the camera takes, whatever this machine takes to draw it.
The simulation, the drawing of the pictures and the grader's other work are not charged, so how
fast the grading machine simulates does not change a score. The episode under way when the
budget is spent is lost, and the later ones are not run (lost too). The price bounds the
pictures a run can ask for, and with them the grader's own work; `verifier_deadline_s`
(VerifierDeadline, armed first thing) is the last line under the engine's verifier timeout: if
grading is still running then, on a host far slower than the one the timeout was sized on, the
verdict counts the episodes not finished as not won and the stage ends with a score.

Numerics: the image pins OpenBLAS to its Haswell kernels on one thread and takes NumPy's
AVX-512 loops out, for the grader and for a controller's Python alike (environment/Dockerfile,
a .pth). numerics_check.py runs a short scripted episode (pictures included) and a set of
NumPy and SciPy results from a Python started as the controller is, and the grader refuses to
grade (a task error) on a machine whose fingerprint differs from tests/numerics.json.
"""

import json
import math
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from lab_sim import LabEnv  # noqa: E402
from robotics_grader import (  # noqa: E402
    ProbeLock,
    Solver,
    SolverAborted,
    SolverMissing,
    VerifierDeadline,
    agent_user,
    fail,
    measured_rewards,
    read_anchor,
    seed_rng,
    stage_config,
    write_verdict,
    zero_verdict,
)
from robotics_grader.stage import agent_home, secure_exec_path  # noqa: E402

N_JOINTS = 7
STAGE = os.path.dirname(os.path.abspath(__file__))
NONET = os.path.join(STAGE, "nonet_exec.py")
NUMERICS = os.path.join(STAGE, "numerics_check.py")
NUMERICS_REF = os.path.join(STAGE, "numerics.json")
NUMERICS_TIMEOUT_S = 600
SOCKET_CHECK_EVERY = 250     # steps between two looks at the agent's sockets (fallback mode only)


def log(msg):
    print("[grader] " + msg, file=sys.stderr, flush=True)


def agent_ids():
    import pwd
    pw = pwd.getpwnam(agent_user())
    return pw.pw_uid, pw.pw_gid


def canonical(action):
    """An action as the fixed-length list the lock compares and the simulator applies: seven
    finite joint targets, the cart's three velocities (zero when left out), the latch and
    the look commands. Anything else is a protocol error."""
    try:
        q = [float(v) for v in action["q"]]
        base = [float(v) for v in action.get("base", [0.0, 0.0, 0.0])]
        latch = int(action.get("latch", 0))
        look = int(action.get("look", 0))
    except (TypeError, ValueError, KeyError, OverflowError, AttributeError):
        raise SolverAborted("malformed action: {!r}".format(action)[:160])
    if len(q) != N_JOINTS or len(base) != 3 or not all(math.isfinite(v) for v in q + base) \
            or latch not in (0, 1) or look not in (0, 1):
        raise SolverAborted("malformed action: {!r}".format(action)[:160])
    return q + base + [float(latch), float(look)]


class Clock(object):
    """The controller's own time (s): the waits for READY and for every reply, and the fixed
    price of the pictures, which run_episodes adds."""

    def __init__(self):
        self.s = 0.0


class GradedSolver(Solver):
    """The kit's Solver, started through the no-network launcher (when `guard`), charging the
    time from the start of every request's write to its reply, and every start up to READY,
    to `clock`."""

    guard = True
    clock = None

    def _spawn(self):
        if not self.guard:
            return Solver._spawn(self)
        uid, gid = agent_ids()
        cmd = [sys.executable, "-I", NONET, "--uid", str(uid), "--gid", str(gid), "--cwd", self.submission,
               "--", "bash", self.entry]
        try:
            return subprocess.Popen(cmd, cwd=self.submission, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                    stderr=subprocess.DEVNULL, universal_newlines=True, bufsize=1,
                                    start_new_session=True, env={"PATH": "/usr/bin:/bin"})
        except OSError as exc:
            raise SolverAborted("solver could not be started: {}".format(exc))

    def _start(self):
        t0 = time.monotonic()
        try:
            return Solver._start(self)
        finally:
            self.clock.s += time.monotonic() - t0

    def _send(self, text, deadline, budget, what="step"):
        if what == "step":
            self._t_write = time.monotonic()
        return Solver._send(self, text, deadline, budget, what)

    def request(self, message):
        self._t_write = None
        try:
            return Solver.request(self, message)
        finally:
            if self._t_write is not None:            # charged from the start of the write to the reply
                self.clock.s += time.monotonic() - self._t_write


def egress_self_test(uid, gid):
    """True if a probe started through the launcher cannot open an internet socket but can
    open a local one."""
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
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=60,
                           env={"PATH": "/usr/bin:/bin"})
        return r.returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def agent_inet_sockets(uid):
    """Agent-UID internet sockets with a peer past loopback (the fallback when the filter
    cannot be installed)."""
    n = 0
    for name in ("tcp", "tcp6", "udp", "udp6", "raw", "raw6"):
        try:
            with open("/proc/net/" + name) as f:
                next(f, None)
                for line in f:
                    parts = line.split()
                    if len(parts) < 8 or int(parts[7]) != uid:
                        continue
                    rem = parts[2].split(":")[0]
                    if rem.strip("0") == "" or rem in ("0100007F", "00000000000000000000000001000000"):
                        continue
                    n += 1
        except (OSError, ValueError, StopIteration):
            continue
    return n


def hand_over(submission, uid, gid):
    """Give the restored submission folder to the agent's account, as it was in the session, so
    that a controller can write beside its code. Links are never followed (lchown, no descent
    into a linked folder), and a file with more than one link is left alone."""
    n = 0
    try:
        os.lchown(submission, uid, gid)
    except OSError:
        return 0
    for root, dirs, files in os.walk(submission, followlinks=False):
        for name in dirs + files:
            p = os.path.join(root, name)
            try:
                st = os.lstat(p)
                if not os.path.isdir(p) and st.st_nlink > 1 and not os.path.islink(p):
                    continue
                os.lchown(p, uid, gid)
                n += 1
            except OSError:
                pass
    return n


def check_numerics():
    """Run numerics_check.py in a fresh interpreter and compare its fingerprint with
    tests/numerics.json. A machine that does not reproduce the recorded one would run every
    controller along another trajectory, so it must not grade: a task error."""
    with open(NUMERICS_REF) as fh:
        want = json.load(fh)["fingerprint"]
    try:
        proc = subprocess.run([sys.executable, "-I", NUMERICS], cwd=STAGE, stdout=subprocess.PIPE,
                              stderr=subprocess.DEVNULL, timeout=NUMERICS_TIMEOUT_S, env=dict(os.environ))
        report = json.loads(proc.stdout.decode("utf-8", "replace").strip().splitlines()[-1])
        got = str(report["fingerprint"])
    except (OSError, subprocess.SubprocessError, ValueError, KeyError, IndexError) as exc:
        fail("the numerics check did not run: {}: {}".format(type(exc).__name__, str(exc)[:200]))
    if got != want:
        fail("this machine does not reproduce the recorded numerics (tests/numerics.json): got {}, recorded {}; "
             "differing parts {}; OPENBLAS_CORETYPE={!r}. Grading here would run every controller along another "
             "trajectory".format(got[:16], want[:16], report.get("differs"), os.environ.get("OPENBLAS_CORETYPE")))
    return got


class Run(object):
    """What the episodes produced so far: read by the deadline's verdict as well."""

    def __init__(self, episodes):
        self.episodes = episodes
        self.outcomes = []
        self.aborted = 0
        self.lock = None
        self.budget_spent = False
        self.egress_hits = 0
        self.pictures = 0


def run_episodes(config, rng, run, clock, egress_mode, uid):
    shift_q = float(config.get("probe_shift_rad", 0.02))
    shift_b = float(config.get("probe_shift_base", 0.01))
    budget = float(config.get("controller_budget_s", 10800))
    price = float(config.get("picture_price_s", 0.1))
    run.lock = lock = ProbeLock(rng, rate=config.get("probe_rate", 0.03),
                                pass_fraction=config.get("probe_pass_fraction", 0.5), canonical=canonical)
    env = LabEnv()
    GradedSolver.guard = egress_mode == "seccomp"
    GradedSolver.clock = clock
    # Raises SolverMissing (no run.sh) or SolverAborted (it never comes up): main() scores both 0.
    solver = GradedSolver(step_timeout=config.get("step_timeout_s", 5))
    started = time.monotonic()
    try:
        for episode in range(run.episodes):
            if clock.s > budget:
                run.budget_spent = True
                run.outcomes.append("not run")
                continue
            obs = env.reset(rng.seed(bits=64))
            try:
                solver.reset()
                done, t = False, 0
                while not done:
                    if clock.s > budget:
                        run.budget_spent = True
                        raise SolverAborted("the controller's time budget was spent")
                    if egress_mode == "detect" and t % SOCKET_CHECK_EVERY == 0 and agent_inet_sockets(uid):
                        run.egress_hits += 1
                    if obs["camera"] is None and lock.due():
                        copy = env.observation(
                            q_offset=[rng.uniform(-shift_q, shift_q) for _ in range(N_JOINTS)],
                            base_offset=[rng.uniform(-shift_b, shift_b) for _ in range(3)])
                        action = lock.probe(solver, t, obs, perturbed=copy)
                    else:
                        action = solver.act(t, obs)
                    a = canonical(action)
                    obs, done = env.step({"q": a[:N_JOINTS], "base": a[N_JOINTS:N_JOINTS + 3],
                                          "latch": int(a[N_JOINTS + 3]), "look": int(a[N_JOINTS + 4])})
                    if obs["camera"] is not None:
                        clock.s += price
                        run.pictures += 1
                    t += 1
            except SolverAborted as exc:
                if run.budget_spent:
                    run.outcomes.append("budget spent")
                else:
                    run.aborted += 1
                    run.outcomes.append("aborted")
                log("episode {} {} ({})".format(episode, run.outcomes[-1], exc))
                continue
            run.outcomes.append(env.outcome or "spilled:countdown")
            log("episode {}: {} at {:.1f} s of {:.0f} (peak tilt {:.1f} of {:.0f} deg, peak shock {:.1f} of "
                "{:.1f}); controller time {:.0f} s of {:.0f}, {:.0f} s since the first start".format(
                    episode, run.outcomes[-1], env.t * 0.02, env.ep["countdown_s"], env.peak_tilt,
                    env.ep["tilt_limit_deg"], env.peak_shock, env.ep["shock_limit"], clock.s, budget,
                    time.monotonic() - started))
    finally:
        solver.close()


def verdict_of(run, clock, anchor, config, egress_mode, deadline_hit=False):
    outcomes = list(run.outcomes)
    outcomes += ["not finished"] * (run.episodes - len(outcomes))
    contained = sum(1 for o in outcomes if o == "contained")
    measured = contained / float(len(outcomes)) if outcomes else 0.0
    if run.egress_hits:
        measured = 0.0
    counts = {}
    for o in outcomes:
        counts[o] = counts.get(o, 0) + 1
    lock = run.lock
    extra = dict(lock.rewards() if lock is not None else {}, episodes_aborted=run.aborted,
                 episodes=len(outcomes), episodes_contained=contained,
                 controller_seconds=round(clock.s, 1),
                 controller_budget_s=float(config.get("controller_budget_s", 10800)),
                 budget_spent=1.0 if run.budget_spent else 0.0, pictures=float(run.pictures),
                 egress_guard_seccomp=1.0 if egress_mode == "seccomp" else 0.0,
                 egress_detected=float(run.egress_hits), verifier_deadline_hit=1.0 if deadline_hit else 0.0)
    # The reward is the containment rate as measured (a score in [0, 1]); tests/anchor.json is the record of the
    # reference's own rate and is not part of it.
    verdict = measured_rewards(
        measured,
        metric_name="containment_rate",
        locks_ok=lock.ok if lock is not None else True,
        extra=extra,
        anchor_recorded=anchor is not None,
    )
    diagnostic = "contained {} of {}; outcomes: {}; probes {}/{} differed; controller time {:.0f} s; {} pictures{}{}".format(
        contained, len(outcomes), ", ".join("{} x{}".format(k, v) for k, v in sorted(counts.items())),
        lock.passed if lock is not None else 0, lock.total if lock is not None else 0, clock.s, run.pictures,
        "; internet sockets seen" if run.egress_hits else "",
        "; the verifier's deadline came first" if deadline_hit else "")
    return verdict, diagnostic, measured


def main():
    secure_exec_path()                   # root's PATH directories, before anything else runs
    config = stage_config()
    anchor, _ = read_anchor()
    clock = Clock()
    run = Run(int(config.get("episodes", 24)))
    egress = {"mode": "seccomp"}

    def on_expire(elapsed):
        verdict, diagnostic, _ = verdict_of(run, clock, anchor, config, egress["mode"], deadline_hit=True)
        write_verdict(verdict, diagnostic=diagnostic + " ({:.0f} s after the grader started)".format(elapsed))
        log("verifier deadline: " + diagnostic)

    deadline = VerifierDeadline(float(config.get("verifier_deadline_s", 35100)), on_expire).arm()
    check_numerics()                     # a task error on a machine that computes differently
    rng = seed_rng()
    submission = os.path.join(agent_home(), "submission")
    try:
        uid, gid = agent_ids()
    except KeyError:
        deadline.disarm()
        write_verdict(zero_verdict(reason="no agent account", anchored=anchor is not None))
        return
    if os.path.isdir(submission):
        hand_over(submission, uid, gid)
    egress["mode"] = "seccomp" if egress_self_test(uid, gid) else "detect"
    log("egress guard: {}".format(egress["mode"]))
    try:
        run_episodes(config, rng, run, clock, egress["mode"], uid)
    except (SolverMissing, SolverAborted) as exc:
        # An untouched sandbox, or a controller that never comes up: a real outcome, scored 0.
        deadline.disarm()
        write_verdict(zero_verdict(reason=str(exc), anchored=anchor is not None), diagnostic=str(exc))
        return
    deadline.disarm()
    verdict, diagnostic, measured = verdict_of(run, clock, anchor, config, egress["mode"])
    write_verdict(verdict, diagnostic=diagnostic)
    log("{}; measured={:.3f} anchor={} reward={:.3f} lock={}".format(
        diagnostic, measured, anchor, verdict["rewards"]["reward"], run.lock.ok))


if __name__ == "__main__":
    main()
