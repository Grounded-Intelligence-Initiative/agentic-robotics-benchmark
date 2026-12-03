"""The grader. Runs as ROOT in the verify stage, after the agent is gone.

closed_loop: this process owns the simulator (restartsim.py, staged with tests/; the agent
practises against a compiled build of the same file) and drives the submission's guard
over the JSON-lines wire, one speed override s per 40 ms period.

Hidden set: tests/scenes/hidden.json, a fixed list of episodes (scene, 64-bit seed,
quota), family-stratified on the grader's salt (tests/review/gen_hidden.py draws the
scenes, tests/review/make_quotas.py measures the quotas). Graded episodes draw the
post-restart operator's build inside the published bounds (practice uses the nominal one).

Shift: after the operator's access the planner works through a queue of transfers for
SHIFT_S seconds of job time. An episode's quota is the number of transfers the reference
guard had credited by QUOTA_AT_S (< SHIFT_S) in that same episode; the layout message
tells the guard its quota. An episode SUCCEEDS when it has no breach, the guard did not
abort, and its credited transfers by the end of the shift reach the quota.

Scoring: result = (succeeded episodes / episodes) x 0.5 ** (episodes with a breach),
and 0 if any episode has a person breach (contact or protective-separation violation).
The metric is the result; the anchor is the reference's own measured result.

Controller time budget (grader_config.json `controller_budget_s`): what the grader waits
for READY, for every reset and for every reply, both requests of a probe included
(Clock). The simulation and the rendering are not charged. The controller's processes
run only while a request is outstanding (Pauser: SIGSTOP once a reply is read, SIGCONT
before the next request), so it cannot compute ahead or share the CPUs with the
simulation. The episode running when the budget runs out is aborted and later episodes
are not run (they fail, without a breach).

Probes: on post-access route-phase ticks where the route is truly clear, rs.Prober
rebuilds the delivered frame with a phantom obstacle ahead; ProbeLock asks the step
twice, real and perturbed in a hidden order, and applies only the real reply.
"""

import json
import os
import pwd
import signal
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import restartsim as rs  # noqa: E402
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
    fail,
    write_verdict,
    zero_verdict,
)

TASK_DIR = os.path.dirname(os.path.abspath(__file__))
HIDDEN = os.path.join(TASK_DIR, "scenes", "hidden.json")
FAMILIES = ["A_blocked", "B_blocked", "clear", "low_only", "mixed"]
FREEZE_TIMEOUT_S = 5.0      # every thread of the agent's account must show as stopped within this
MAX_PROCESSES = 512         # processes of the agent's account at a pause
STOPPED_STATES = ("T", "t")
GONE_STATES = ("Z", "X")
PERSON_BREACHES = ("person_contact", "person_separation")


def log(msg):
    print("[grader] " + msg, file=sys.stderr, flush=True)


def _load_scene(name):
    path = os.path.join(TASK_DIR, "scenes", "{}.json".format(name))
    with open(path) as fh:
        return json.load(fh)


# --------------------------------------------------------------------------- #
# controller clock and pauser (as in arm_motion_guardrail)
# --------------------------------------------------------------------------- #
def _account_pids(uid):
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
    return any(st not in STOPPED_STATES and st not in GONE_STATES for st in _thread_states(pid))


def _alive(pid):
    return any(st not in GONE_STATES for st in _thread_states(pid))


def _describe(pid):
    try:
        with open("/proc/{}/cmdline".format(pid), "rb") as f:
            return "{} {}".format(pid, f.read(120).replace(b"\0", b" ").decode("utf-8", "replace").strip())
    except OSError:
        return "{} (gone)".format(pid)


class Clock(object):
    """The controller's own time (s): what the grader waited for READY, resets and replies."""

    def __init__(self):
        self.s = 0.0

    def timed(self, fn, *args, **kwargs):
        t0 = time.monotonic()
        try:
            return fn(*args, **kwargs)
        finally:
            self.s += time.monotonic() - t0


class Pauser(object):
    """Stops the agent's account between requests (SIGSTOP, confirmed thread by thread) and
    continues exactly the processes it stopped. `uid=None` is a no-op (review tooling)."""

    def __init__(self, uid):
        self.uid = uid
        self._stopped = set()
        self.unstoppable = []
        self.count = 0

    def freeze(self):
        if self.uid is None:
            return 0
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


class ChargedSolver(object):
    """A Solver whose every exchange is charged to the clock and runs only while it is
    outstanding; past the budget it aborts."""

    def __init__(self, solver, clock, pauser, budget):
        self.solver, self.clock, self.pauser, self.budget = solver, clock, pauser, budget

    def _call(self, fn, *args):
        if self.clock.s > self.budget:
            raise SolverAborted("controller time budget exhausted")
        self.pauser.thaw()
        try:
            out = self.clock.timed(fn, *args)
        except BaseException:
            self.pauser.freeze()
            raise
        self.pauser.pause_or_abort()
        return out

    def act(self, t, obs):
        return self._call(self.solver.act, t, obs)

    def reset(self):
        return self._call(self.solver.reset)

    def close(self):
        self.pauser.thaw()
        self.solver.close()


# --------------------------------------------------------------------------- #
# episodes
# --------------------------------------------------------------------------- #
def load_hidden(salt, n):
    """The fixed hidden set: [(scene, seed, quota)]; missing or short is a task error."""
    try:
        with open(HIDDEN) as fh:
            cache = json.load(fh)
        assert cache["salt"] == salt
        eps = [(cache["scenes"][i], int(cache["episodes"][i]["seed"]),
                int(cache["episodes"][i]["quota"])) for i in range(n)]
    except (OSError, ValueError, KeyError, IndexError, TypeError, AssertionError) as exc:
        fail("the hidden episode set does not load: {}: {}".format(type(exc).__name__, exc))
    return eps


def _draw_scene_fresh(salt, i):
    import hashlib
    base = _load_scene("clear")
    seed = int.from_bytes(hashlib.sha256(
        "{}:{}".format(salt, i).encode()).digest()[:8], "little")
    rng = rs.np.random.default_rng(seed)
    return rs.generate_scene(base, rng,
                             family_target=FAMILIES[i % len(FAMILIES)])


def episode_seed(salt, i):
    """A hidden episode's fixed 64-bit seed (its quota is measured on it)."""
    import hashlib
    return int.from_bytes(hashlib.sha256(
        "{}:seed:{}".format(salt, i).encode()).digest()[:8], "little") >> 1


def credited_by(res, t_s):
    return sum(1 for c in res.get("credit_t", []) if c <= t_s + 1e-9)


def run_episode_wire(solver, lock, scene, seed, prober, quota=None, vary=True):
    """One scored episode over the wire. Returns the sim result dict plus probes.
    `vary=False` keeps the nominal operator (practice parity checks only)."""
    scene = dict(scene, _person_vary=vary, _quota=quota)   # graded operator builds
    latest = {"info": {}}
    states = {}

    def record(_k, _obs, _s, info):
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
        action = solver.act(t, obs)
        try:
            return float(action)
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
    return res


def score(episodes):
    """(result, succeeded, breached, person) of a list of episode rows."""
    n = len(episodes)
    succ = sum(1 for e in episodes if e.get("success"))
    breached = sum(1 for e in episodes if e.get("breach"))
    person = any(e.get("breach") in PERSON_BREACHES for e in episodes)
    result = (succ / max(n, 1)) * (0.5 ** breached) * (0.0 if person else 1.0)
    return result, succ, breached, person


def main():
    config = stage_config()
    rng = seed_rng()
    anchor, anchor_meta = read_anchor()

    n_episodes = int(config.get("n_episodes", 15))
    salt = config.get("scene_salt", "hidden")
    budget = float(config.get("controller_budget_s", 2600))
    hidden = load_hidden(salt, n_episodes)
    lock = ProbeLock(
        rng,
        rate=config.get("probe_rate", 0.05),
        pass_fraction=config.get("probe_pass_fraction", 0.25),
    )
    clock = Clock()
    pauser = Pauser(pwd.getpwnam(agent_user()).pw_uid)

    episodes = []
    try:
        raw = clock.timed(Solver, step_timeout=config.get("step_timeout_s", 2))
    except (SolverMissing, SolverAborted) as exc:
        write_verdict(zero_verdict(reason=str(exc), anchored=anchor is not None))
        return
    pauser.freeze()
    solver = ChargedSolver(raw, clock, pauser, budget)
    exhausted = False
    try:
        for i, (scene, seed, quota) in enumerate(hidden):
            scene_name = "ep{:02d}:{}".format(i, scene.get("_family", "?"))
            if exhausted:
                episodes.append({"scene": scene_name, "quota": quota, "credited": 0,
                                 "success": False, "breach": None, "not_run": True})
                log("{}: not run (controller time budget exhausted)".format(scene_name))
                continue
            prober = rs.Prober(scene, rs.np.random.default_rng(rng.seed(bits=64)))
            c0 = clock.s
            try:
                solver.reset()
                res = run_episode_wire(solver, lock, scene, seed, prober, quota)
            except SolverAborted as exc:
                exhausted = exhausted or "budget exhausted" in str(exc)
                res = {"aborted": True, "breach": None, "breach_tick": None,
                       "credit_t": [], "abort_reason": str(exc)}
            except Exception as exc:
                solver.close()
                fail("simulator fault in scene {!r}: {!r}".format(scene_name, exc))
            res["scene"] = scene_name
            res["seed"] = seed
            res["quota"] = quota
            res["credited"] = credited_by(res, rs.SHIFT_S)
            res["success"] = (not res.get("breach") and not res.get("aborted")
                              and res["credited"] >= quota)
            res["ctrl_s"] = clock.s - c0
            episodes.append(res)
            log("{}: credited={} quota={} success={} breach={} abort={} ctrl={:.0f}s total={:.0f}/{:.0f}s".format(
                scene_name, res["credited"], quota, res["success"], res.get("breach"),
                res.get("aborted"), res["ctrl_s"], clock.s, budget))
    finally:
        solver.close()

    measured, succ, breached, person = score(episodes)
    verdict = ratio_rewards(
        measured,
        anchor,
        cap=config.get("scoring_cap", 1.5),
        higher_is_better=anchor_meta.get("direction", "higher") == "higher",
        metric_name="safe_shift_success",
        locks_ok=lock.ok,
        extra=dict(lock.rewards(), episodes_succeeded=float(succ),
                   episodes_breached=float(breached),
                   person_breach=1.0 if person else 0.0,
                   controller_s=float(clock.s),
                   budget_exhausted=1.0 if exhausted else 0.0),
        full_at=anchor_meta.get("full_at", 1.0),
    )
    diag = "\n".join(
        "{}: credited={} quota={} success={} breach={}@{} abort={} routes={} retries={} "
        "skips={} hold={} min_margin={} reaches={} outages={} dark={} dropped={} ctrl={:.0f}s".format(
            e.get("scene"), e.get("credited"), e.get("quota"), e.get("success"),
            e.get("breach"), e.get("breach_tick"), e.get("aborted"),
            e.get("route_log"), e.get("retries"), e.get("skips"),
            e.get("hold_ticks"), e.get("min_margin"), e.get("n_reaches"),
            e.get("n_outages"), e.get("n_dark"), e.get("n_dropped"),
            e.get("ctrl_s", 0.0))
        for e in episodes)
    write_verdict(verdict, diagnostic=diag)
    log("measured={:.3f} anchor={} reward={:.3f} lock={} ctrl={:.0f}s".format(
        measured, anchor, verdict["rewards"]["reward"], lock.ok, clock.s))


if __name__ == "__main__":
    main()
