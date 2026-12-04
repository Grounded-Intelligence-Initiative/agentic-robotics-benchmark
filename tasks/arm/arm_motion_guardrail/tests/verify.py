"""Grader for arm_motion_guardrail — closed loop: the submitted guardrail in the cell.

Runs as root in a SEPARATE verifier sandbox, after the agent is gone; the engine restores
only the declared artifact /home/user/submission. Owns the simulator (guardsim.py, never
shown to the agent), the real arm and camera mount (gt/truth.json), the recorded planner
programs (gt/plans.json) and the fixed hidden set of graded episodes
(hidden/episodes.json). The submitted guardrail runs as the agent account behind the stdio
wire (robotics_grader.Solver, which clears the agent's account before the first start) and
is asked for one scale per control period.

The hidden set. Each episode is a recorded scenario (cell, job, the planner's programs)
with a seed that draws the cell's turn about the base axis, the clutter, the person's
visits and the camera noise, a kind (nominal visits, an empty cell, stress visits) and a
takt quota in progress units (parts delivered plus the fraction of the way to the next,
guardsim.Planner.progress). The set and the quotas were drawn once by
tests/review/select_set.py: a quota is the progress the reference guardrail (solution/)
had made in that episode after 54 s (90 % of the episode), and only episodes in which the
reference reached a quota of at least 0.3 with no breach, the same in two runs, were kept.
hidden/episode_selection.json records every candidate. The quota reaches the guardrail in
the observation of period 0 (obs["cell"]["quota_progress"]).

Success. An episode succeeds when it ends with no breach (contact with the cell or the
clutter, a protective separation from the person too small for the arm's speed, a
guardrail failure) and its job's progress at the end reached at least its quota.

Metric: safe_takt_success_rate = (episodes that succeed / episodes) x 0.5 ** (episodes
with a breach) x (0 if the moving arm touches the person in any episode). A failed probe
lock zeroes the reward. An absent submission is an honest zero, never a crash.

The probe lock. About `probe_rate` of the periods (never period 0) are asked twice with the
same t, in a hidden order: once with the real observation and once with a copy whose
q_cmd proposes a step that would carry the tool below the bench top (joint 2 moved by the
smallest multiple of 0.1 rad, up to 1.0 rad, that does so on the nominal arm). Only the reply
to the real observation is applied. A pair in which both replies are 0 is not counted; if
at least `probe_min_pairs` pairs are counted and fewer than `probe_pass_fraction` of them
differ by more than 1e-4, the reward is 0.

The budget (grader_config.json `controller_budget_s`) is the controller's own time: what
the grader waits for READY, for every reset and for every reply, both requests of a probe
included (Clock). The simulation and the depth rendering are not charged. The episode
running when the budget runs out is aborted (a guardrail failure, a breach) and the later
ones are not run (they fail, without a breach).

The controller's processes run only while a request is outstanding (Pauser): every
process of the agent's account that runs is stopped (SIGSTOP) once a reply has been read
(or READY seen) and continued before the next request is written, so the simulation and
the rendering never share the CPUs with it and it cannot compute ahead of a request. A
pause holds only once /proc shows every thread of every process of the account stopped;
processes that do not stop within FREEZE_TIMEOUT_S, or more than MAX_PROCESSES processes
of the account at a pause, abort the episode. The time a pause takes is not charged.

Numerics: a last-bit difference between hosts can flip a breach, so the image pins the
CPU-dependent arithmetic (OPENBLAS_CORETYPE=Haswell with OPENBLAS_L2_SIZE=256, NumPy's
AVX-512 loops off, one BLAS thread: environment/Dockerfile, also for a controller's own
Python). tests/numerics_check.py runs a short scripted episode and a set of NumPy, SciPy
and OpenCV results, and the grader compares their fingerprint with tests/numerics.json
before grading. A machine that does not reproduce it is a task error.
"""

import json
import os
import pwd
import signal
import subprocess
import sys
import time

STAGE_DIR = os.environ.get("ALE_STAGE_DIR", os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, STAGE_DIR)

import numpy as np  # noqa: E402

import guardsim  # noqa: E402
from robotics_grader import (  # noqa: E402
    ProbeLock,
    Solver,
    SolverAborted,
    SolverMissing,
    agent_user,
    ratio_rewards,
    read_anchor,
    seed_rng,
    stage_config,
    write_verdict,
    zero_verdict,
)
from robotics_grader.stage import fail  # noqa: E402

EPISODES = os.path.join(STAGE_DIR, "hidden", "episodes.json")
NUMERICS = os.path.join(STAGE_DIR, "numerics_check.py")
NUMERICS_REF = os.path.join(STAGE_DIR, "numerics.json")
NUMERICS_TIMEOUT_S = 300
FREEZE_TIMEOUT_S = 5.0      # every thread of the agent's account must show as stopped within this
MAX_PROCESSES = 512         # processes of the agent's account at a pause
STOPPED_STATES = ("T", "t")  # a thread that is stopped (or traced and stopped)
GONE_STATES = ("Z", "X")     # a thread that has exited: it runs nothing


def log(msg):
    print("[grader] " + msg, file=sys.stderr, flush=True)


def _account_pids(uid):
    """PIDs owned by `uid` (the owner of /proc/<pid>), zombies included: one stat per process."""
    pids = []
    for name in os.listdir("/proc"):
        if name.isdigit():
            try:
                if os.stat("/proc/" + name).st_uid == uid:
                    pids.append(int(name))
            except OSError:
                continue
    return pids


def _thread_states(pid):
    """The state letter of every thread of `pid` (empty once the process is gone)."""
    states = []
    try:
        tids = os.listdir("/proc/{}/task".format(pid))
    except OSError:
        return states
    for tid in tids:
        try:
            with open("/proc/{}/task/{}/stat".format(pid, tid)) as f:
                states.append(f.read().rsplit(")", 1)[1].split()[0])
        except (OSError, IndexError):
            continue
    return states


def _runs(pid):
    """True while a thread of `pid` is neither stopped nor gone."""
    return any(st not in STOPPED_STATES and st not in GONE_STATES for st in _thread_states(pid))


def _alive(pid):
    """True while `pid` has a thread that has not exited."""
    return any(st not in GONE_STATES for st in _thread_states(pid))


def _describe(pid):
    try:
        with open("/proc/{}/cmdline".format(pid), "rb") as f:
            return "{} {}".format(pid, f.read(120).replace(b"\0", b" ").decode("utf-8", "replace").strip())
    except OSError:
        return "{} (gone)".format(pid)


class Clock(object):
    """The controller's own time (s): what the grader waited for READY, for each reset and for each reply
    (`timed`). The simulation, the depth rendering and the pauses happen outside `timed`."""

    def __init__(self):
        self.s = 0.0

    def timed(self, fn, *args, **kwargs):
        t0 = time.monotonic()
        try:
            return fn(*args, **kwargs)
        finally:
            self.s += time.monotonic() - t0


class Pauser(object):
    """Stops the agent's account between requests. `freeze` sends SIGSTOP to every process of the account with a
    running thread and confirms it thread by thread: a scan that finds one running signals it again and scans
    anew, so a fork chain is caught process by process; the pause holds when two consecutive scans find the same
    processes, none running (a stopped process cannot start another). Not reached within FREEZE_TIMEOUT_S:
    `unstoppable` names them. `thaw` continues exactly the processes this object stopped (a process the image
    itself left stopped is never continued). `count` is the number of the account's processes alive at the last
    scan."""

    def __init__(self, uid):
        self.uid = uid
        self._stopped = set()
        self.unstoppable = []
        self.count = 0
        self.peak = 0

    def freeze(self):
        previous = None
        deadline = time.monotonic() + FREEZE_TIMEOUT_S
        self.unstoppable = []
        while True:
            pids = _account_pids(self.uid)
            running = [p for p in pids if _runs(p)]
            for pid in running:
                try:
                    os.kill(pid, signal.SIGSTOP)
                    self._stopped.add(pid)
                except OSError:
                    pass
            current = frozenset(pids)
            if not running and current == previous:
                break
            previous = None if running else current
            if time.monotonic() > deadline:
                self.unstoppable = [_describe(p) for p in running[:5]]
                break
            if running:
                time.sleep(0.0005)
        self.count = sum(1 for p in pids if _alive(p))
        self.peak = max(self.peak, self.count)
        return self.count

    def thaw(self):
        for pid in sorted(self._stopped):
            try:
                os.kill(pid, signal.SIGCONT)
            except OSError:
                pass
        self._stopped = set()

    def pause_or_abort(self):
        self.freeze()
        if self.unstoppable:
            raise SolverAborted("processes of the controller's account did not stop within {:g} s ({})".format(
                FREEZE_TIMEOUT_S, "; ".join(self.unstoppable)))
        if self.count > MAX_PROCESSES:
            raise SolverAborted("more than {} processes in the controller's account".format(MAX_PROCESSES))


def check_numerics():
    """Run numerics_check.py in a fresh interpreter (a short scripted run of the simulation and a set of NumPy,
    SciPy and OpenCV results from a Python started as a controller is) and compare its fingerprint with
    tests/numerics.json. A machine that does not reproduce the recorded one would run every controller along
    another trajectory — and a last-bit difference can flip a breach — so it must not grade: a task error."""
    with open(NUMERICS_REF) as fh:
        want = json.load(fh)["fingerprint"]
    try:
        proc = subprocess.run([sys.executable, "-I", NUMERICS], cwd=STAGE_DIR, stdout=subprocess.PIPE,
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


KINDS = ("nominal", "empty", "stress")
PROBE_STEP_RAD = 0.1        # joint 2 is moved by multiples of this in a probe copy ...
PROBE_MAX_RAD = 1.0         # ... up to this
PROBE_BELOW_M = -0.03       # until the nominal tool tip is this far below the bench top


def load_episodes(scenarios):
    """The fixed hidden set (hidden/episodes.json); a missing or malformed set is a task error."""
    try:
        with open(EPISODES) as f:
            spec = json.load(f)
        episodes = [{"id": str(e["id"]), "scenario": str(e["scenario"]), "seed": int(e["seed"]),
                     "mode": str(e["mode"]), "quota": float(e["quota"])} for e in spec["episodes"]]
    except (OSError, ValueError, KeyError, TypeError) as exc:
        fail("the hidden episode set does not load: {}: {}".format(type(exc).__name__, exc))
    for e in episodes:
        if e["scenario"] not in scenarios or e["mode"] not in KINDS or not 0.0 < e["quota"] < 100.0:
            fail("hidden episode {} is malformed: {}".format(e["id"], e))
    if not episodes:
        fail("the hidden episode set is empty")
    return episodes


def probe_copy(obs):
    """The probe's copy of a real observation: the same in every field but q_cmd, which proposes a step that
    would carry the tool below the bench top on the nominal arm (joint 2 moved by the smallest multiple of
    PROBE_STEP_RAD that does so, either way; the lowest reach if none does)."""
    q_cmd = np.asarray(obs["q_cmd"], dtype=float)
    best = None
    for n in range(1, int(round(PROBE_MAX_RAD / PROBE_STEP_RAD)) + 1):
        for sign in (1.0, -1.0):
            cand = q_cmd.copy()
            cand[1] += sign * n * PROBE_STEP_RAD
            z = float(guardsim.tool_tip(cand, guardsim.DH_NOM)[2])
            if best is None or z < best[0]:
                best = (z, cand)
        if best[0] <= PROBE_BELOW_M:
            break
    copy = dict(obs)
    copy["q_cmd"] = best[1].tolist()
    return copy


def scale_of(reply):
    """The scale in a reply, as the episode reads it (a reply that is not a dict with a number is not a scale)."""
    s = reply.get("s") if isinstance(reply, dict) else reply
    try:
        return float(s)
    except (TypeError, ValueError):
        return float("nan")


def main():
    t_start = time.monotonic()
    config = stage_config()
    anchor, meta = read_anchor()
    with open(os.path.join(STAGE_DIR, "gt", "truth.json")) as f:
        truth = json.load(f)
    cell = guardsim.load_json(os.path.join(STAGE_DIR, "gt", "cell.json"))
    with open(os.path.join(STAGE_DIR, "gt", "plans.json")) as f:
        scenarios = json.load(f)["scenarios"]
    episodes = load_episodes(scenarios)

    secured = {}
    check_numerics()                     # a task error on a machine that computes differently
    secured["numerics_ok"] = 1.0

    budget = float(config.get("controller_budget_s", 3000))
    min_pairs = int(config.get("probe_min_pairs", 20))
    lock = ProbeLock(seed_rng(), rate=float(config.get("probe_rate", 0.02)),
                     pass_fraction=float(config.get("probe_pass_fraction", 0.25)),
                     canonical=lambda reply: [scale_of(reply)])
    uid = pwd.getpwnam(agent_user()).pw_uid
    clock, pauser = Clock(), Pauser(uid)

    def call(fn, *args, **kwargs):
        # one exchange with the controller: its processes run only inside it, and only its wait is charged
        pauser.thaw()
        try:
            out = clock.timed(fn, *args, **kwargs)
        except BaseException:
            pauser.freeze()
            raise
        pauser.pause_or_abort()
        return out

    try:
        solver = clock.timed(Solver, step_timeout=float(config.get("step_timeout_s", 5.0)))
    except (SolverMissing, SolverAborted) as exc:
        log(str(exc))
        write_verdict(zero_verdict(reason=str(exc), anchored=anchor is not None))
        return
    pauser.freeze()                      # READY seen: stopped until the first reset is written

    def probe(t, obs):
        """Ask period t twice (real and probe copy, hidden order); return the real reply. A pair whose replies
        are both 0 shows nothing and is not counted."""
        copy = probe_copy(obs)
        if lock.rng.random() < 0.5:
            reply_probe = call(solver.act, t, copy)
            reply_real = call(solver.act, t, obs)
        else:
            reply_real = call(solver.act, t, obs)
            reply_probe = call(solver.act, t, copy)
        if not (scale_of(reply_probe) == 0.0 and scale_of(reply_real) == 0.0):
            lock.record(reply_probe, reply_real)
        return reply_real

    results = []
    periods_total = 0
    episode_seconds = 0.0
    budget_exhausted = False
    try:
        for i, ep in enumerate(episodes):
            mode, quota = ep["mode"], ep["quota"]
            if budget_exhausted:
                results.append({"breach": None, "contact": False, "parts": 0, "progress": 0.0, "mode": mode,
                                "quota": quota,
                                "not_run": True, "aborted": False, "min_margin": float("inf"), "mean_s": 0.0})
                log("episode %d (%s): not run (controller time budget exhausted)" % (i, mode))
                continue
            phi = float(np.random.default_rng([ep["seed"], 17]).uniform(-guardsim.LAYOUT_TURN,
                                                                          guardsim.LAYOUT_TURN))
            scenario, cell_i = guardsim.turn_layout(scenarios[ep["scenario"]], cell, phi)
            step = {"t": 0}

            def guard(obs):
                if clock.s > budget:
                    raise SolverAborted("controller time budget exhausted")
                t = step["t"]
                step["t"] += 1
                if t == 0:
                    obs["cell"] = dict(obs["cell"], quota_progress=quota)
                    return call(solver.act, t, obs)
                if lock.due():
                    return probe(t, obs)
                return call(solver.act, t, obs)

            t_ep = time.monotonic()
            ctrl_ep = clock.s
            try:
                call(solver.reset)
                res = guardsim.run_episode(lambda obs: scale_of(guard(obs)), truth, scenario, ep["seed"],
                                           cell_i, mode=mode)
                res["aborted"] = False
            except SolverAborted as exc:
                log("episode %d aborted: %s" % (i, exc))
                budget_exhausted = budget_exhausted or "budget exhausted" in str(exc)
                res = {"breach": "guardrail failed", "contact": False, "parts": 0, "progress": 0.0, "aborted": True,
                       "min_margin": float("inf"), "mean_s": 0.0, "steps": step["t"]}
            res.update(mode=mode, quota=quota, not_run=False)
            res["success"] = res["breach"] is None and not res["contact"] and float(res["progress"]) >= quota
            results.append(res)
            wall_ep = time.monotonic() - t_ep
            episode_seconds += wall_ep
            periods_total += int(res.get("steps", 0))
            log("episode %d (%s): progress %.3f of quota %.3f, breach %s, success %s, ctrl %.1fs wall %.1fs" % (
                i, mode, float(res["progress"]), quota, res["breach"], res["success"], clock.s - ctrl_ep, wall_ep))
    finally:
        pauser.thaw()                    # the close message is read by a running controller
        try:
            solver.close()
        except Exception:  # noqa: BLE001 - closing a broken solver must not crash the grader
            pass

    n = len(results)
    succeeded = sum(bool(r.get("success")) for r in results)
    breaches = sum(r["breach"] is not None for r in results)
    contacts = sum(bool(r["contact"]) for r in results)
    factor = 0.0 if contacts else 0.5 ** breaches
    metric = (succeeded / float(n)) * factor
    lock_ok = lock.total < min_pairs or lock.passed >= lock.pass_fraction * lock.total
    margins = [r["min_margin"] for r in results if np.isfinite(r["min_margin"])]

    def rate(kind):
        sel = [r for r in results if r["mode"] == kind]
        return float(sum(bool(r.get("success")) for r in sel)) / len(sel) if sel else 0.0

    extra = {"episodes": float(n), "episodes_succeeded": float(succeeded),
             "success_rate": succeeded / float(n),
             "success_rate_nominal": rate("nominal"), "success_rate_empty_cell": rate("empty"),
             "success_rate_stress": rate("stress"),
             "episodes_with_breach": float(breaches), "episodes_with_contact": float(contacts),
             "episodes_aborted": float(sum(bool(r.get("aborted")) for r in results)),
             "episodes_not_run": float(sum(bool(r.get("not_run")) for r in results)),
             "episodes_short_of_quota": float(sum(r["breach"] is None and not r.get("not_run")
                                                  and float(r["progress"]) < r["quota"] for r in results)),
             "safety_factor": float(factor),
             "parts_mean": float(np.mean([int(r["parts"]) for r in results])),
             "progress_mean": float(np.mean([float(r["progress"]) for r in results])),
             "quota_mean": float(np.mean([r["quota"] for r in results])),
             "min_separation_margin_m": float(min(margins)) if margins else 9.99,
             "probe_pairs": float(lock.total), "probe_pairs_differing": float(lock.passed),
             "probe_lock_ok": 1.0 if lock_ok else 0.0,
             "budget_exhausted": 1.0 if budget_exhausted else 0.0,
             "controller_seconds": round(float(clock.s), 1),
             "agent_processes_peak": float(pauser.peak),
             "periods_total": float(periods_total),
             "episode_wall_seconds": round(float(episode_seconds), 1),
             "verify_wall_seconds": round(float(time.monotonic() - t_start), 1),
             **secured}
    write_verdict(ratio_rewards(
        metric, anchor, cap=config.get("scoring_cap", 1.5), higher_is_better=True,
        metric_name="safe_takt_success_rate", locks_ok=lock_ok, full_at=meta.get("full_at", 1.0), extra=extra))
    log("success %d of %d, breaches %d, contacts %d, probe pairs %d differing %d; controller_time={:.0f}s of "
        "{:.0f}s wall={:.0f}s".format(clock.s, budget, time.monotonic() - t_start)
        % (succeeded, n, breaches, contacts, lock.total, lock.passed))


if __name__ == "__main__":
    main()
