"""ROV seabed artefact excavation: the grader's episode loop over the closed_loop wire (used by tests/verify.py).

- The wire: READY, then reset / act / close, one JSON object per line; an action is {"thr", "d", "g", "pump",
  "grip", "clamp", "lamp", "cams", "done"} (`rov_env.py`). A malformed action, a missed deadline or a closed wire aborts the episode (credit 0);
  the solver restarts the controller at the next reset (at most 3 restarts).
- The probe lock (`IdleAwareProbeLock`): a step is asked twice with the same `t`, the true and a perturbed
  observation (`RovEnv.perturbed_observation`) in a hidden order, and only the true reply is applied. Which steps,
  the order and the perturbation come from one stream per episode (`probe_stream`), a function of the episode's index
  in the set and its seed alone.
- Images are rendered for the cameras an action's `cams` asks for (the next observation carries them).
- `truth` (`RovEnv.truth()`) is added to every observation only in a token run (the caller decides).
- The budget (`grader_budget_s`) is the controller's own time (`Clock`: the waits for READY, resets and replies, plus
  `image_cost_s` for every image an action asks for; the simulation and the drawing are not counted). It is checked
  before every request and again after each reply is charged, before the reply is applied: the episode running when
  it runs out is aborted (the reply that used it up is not applied, even an episode's last) and the episodes after it
  are not run; both score 0 and neither counts as scored. A simulator fatal error (`mujoco.FatalError`) or an unstable
  simulation ends that episode at 0 and grading goes on. A renderer failure (`rov_env.RenderError`) propagates: it is
  the grader's own error, not the controller's.
"""

import hashlib
import math
import time

import mujoco
import numpy as np

import episode as EP
import rov_env as E
import rov_sim as S
from robotics_grader import ProbeLock, SolverAborted, seed_rng

STILL = 1e-9                # thrust and both arms' Cartesian steps all within this of zero: no motion
PROBE_TAG = b"rov_seabed_artifact_excavation verify probe schedule 1"   # probe_stream's domain tag
CONFIG = {"probe_rate": 0.01, "probe_pass_fraction": 0.1, "step_timeout_s": 30, "grader_budget_s": None,
          "image_cost_s": 0.05}
MAX_LINE = 1 << 22          # a reply line longer than 4 MiB closes the wire (the episode aborts); an action is ~300 B
SELFTEST_SEED = 1           # the render self-test's episode (not a graded seed)


def flat_action(action):
    """An action as one list of numbers for the kit's comparison."""
    if not isinstance(action, dict):
        return action
    out = list(action.get("thr", []) if isinstance(action.get("thr"), list) else [])
    for s in ("d", "g"):
        a = action.get(s)
        if isinstance(a, dict):
            for k in ("cart", "joint"):
                if isinstance(a.get(k), list):
                    out += [1.0 if k == "joint" else 0.0] + list(a[k])
    for k in ("pump", "grip", "clamp", "lamp", "cams"):
        v = action.get(k, 0)
        out.append(v if isinstance(v, (int, float)) and not isinstance(v, bool) else 0)
    out.append(1.0 if action.get("done") is True else 0.0)
    return out


class IdleAwareProbeLock(ProbeLock):
    """The kit's ProbeLock on the vehicle's action, except that a pair in which BOTH replies command no motion is
    not counted, neither in the total nor as passed: a controller that holds still, having finished or given up,
    shows nothing either way. An action commands no motion when its six thrust numbers and both arms' six Cartesian
    step numbers are all within STILL of zero; a joint command can move an arm, so it always counts.

    Which controllers fail it (fewer than `pass_fraction` of the counted pairs differ): any whose reply does not
    depend on the arms' joints, tool poses, wrist forces or the navigation readings, the parts the perturbed copy
    changes (images are not perturbed). A replayed action stream does; so does a controller that moves only by
    fixed absolute joint targets, or by steps computed only from images."""

    def __init__(self, *args, **kwargs):
        ProbeLock.__init__(self, *args, **kwargs)
        self.idle_skipped = 0

    @staticmethod
    def still(action):
        if not isinstance(action, dict):
            return False
        nums = []
        thr = action.get("thr")
        if not isinstance(thr, list) or len(thr) != 6:
            return False
        nums += thr
        for s in ("d", "g"):
            a = action.get(s)
            if not isinstance(a, dict) or not isinstance(a.get("cart"), list) or len(a["cart"]) != 6:
                return False
            nums += a["cart"]
        for x in nums:
            if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) or abs(x) > STILL:
                return False
        return True

    def record(self, action_probe, action_real):
        if self.still(action_probe) and self.still(action_real):
            self.idle_skipped += 1
            return False
        return ProbeLock.record(self, flat_action(action_probe), flat_action(action_real))

    def rewards(self):
        out = ProbeLock.rewards(self)
        out["probes_idle_skipped"] = float(self.idle_skipped)
        return out


def probe_stream(index, seed):
    """The probe lock's stream for episode `index` of the run, whose seed is `seed`: the kit's seed_rng keyed by
    BLAKE2b over PROBE_TAG, the index and the seed. The environment draws from the seed only through NumPy generators
    seeded with its two 32-bit halves and a small tag; this hash shares nothing with them."""
    digest = hashlib.blake2b(b"%s|%d|%d" % (PROBE_TAG, int(index), int(seed)), digest_size=32).digest()
    return seed_rng(entropy=int.from_bytes(digest, "little"))


def wire_obs(env, obs, unit_id, truth):
    w = E.to_wire(obs)
    w["site"] = unit_id
    if truth:
        w["truth"] = env.truth()
    return w


class Clock(object):
    """The controller's own time (s): what the grader waited for READY, for the reset and for each reply, and what
    `run_episodes` adds for the images an action asks for. The simulation and the drawing happen outside
    `timed`, so the count does not depend on how fast the grading machine simulates or renders."""

    def __init__(self):
        self.s = 0.0

    def timed(self, fn, *args, **kwargs):
        t0 = time.monotonic()
        try:
            return fn(*args, **kwargs)
        finally:
            self.s += time.monotonic() - t0


def images_asked(action):
    """How many images the next observation carries for this action: the set bits of its `cams` mask (0 for an
    action the environment will refuse)."""
    try:
        cams = int(action.get("cams", 0))
    except (AttributeError, TypeError, ValueError, OverflowError):
        return 0
    return bin(cams & S.ALL_CAMS).count("1") if 0 <= cams <= S.ALL_CAMS else 0


def ask(lock, solver, env, t, obs, unit_id, truth, clock=None):
    """Step `t`'s action: one request, or a probe pair when the lock's stream says so. Every step draws once from
    the stream (lock.due); a probed step draws twice more before either request is written (the perturbation's seed,
    then the pair's order), so the draws never depend on the replies. Only the time the grader waits for the
    replies is charged to `clock`; building the request (and the perturbed copy) is the grader's."""
    timed = clock.timed if clock is not None else (lambda fn, *a, **k: fn(*a, **k))
    w = wire_obs(env, obs, unit_id, truth)
    if lock.due():
        other = wire_obs(env, env.perturbed_observation(obs, np.random.default_rng(lock.rng.seed(bits=64))),
                         unit_id, truth)
        return timed(lock.probe, solver, t, w, perturbed=other)
    return timed(solver.act, t, w)


def render_selftest(unit, unit_id, seed=SELFTEST_SEED):
    """Every camera of one episode: the right shape, not flat (std at least 4 levels), mean brightness 3-235.
    Raises E.RenderError."""
    env = E.RovEnv(unit, unit_id, render=True)
    try:
        obs = env.reset(seed)
        for cam in E.CAMS:
            img = obs[cam]
            mean, std = float(img.mean()), float(img.std())
            if (tuple(img.shape) != (S.IMG_H, S.IMG_W, 3) or img.dtype != np.uint8 or std < 4.0
                    or not 3.0 <= mean <= 235.0):
                raise E.RenderError("{} image: shape {}, mean {:.1f}, std {:.1f}".format(cam, tuple(img.shape),
                                                                                       mean, std))
    finally:
        env.close()


def run_episodes(solver, episodes, units, truth, log=None, config=CONFIG, clock=None, on_step=None):
    """Run `episodes` ([(index in the run, unit id, seed)], in order) over one controller. Returns (records, lock); a
    record per episode: index, unit, seed, credit, reason, `scored` (it ran to its end), steps and the score's parts.
    The budget (config `grader_budget_s`) is charged to the controller's own time, `clock` (lock.clock on return):
    what the grader waited for READY (the caller starts the solver inside `clock.timed`), for each reset and reply,
    plus config `image_cost_s` for every image an action asks for. It aborts the episode running when it runs out,
    also when a reply's own charge runs it out (that reply is not applied), and skips the rest (credit 0, not
    scored). The log names an episode by its index and unit, never by
    its seed. A simulator fatal error or an unstable simulation ends that episode
    (credit 0, not scored, `sim_fault`). A renderer failure (E.RenderError) propagates: it is the grader's own
    error. `on_step()`, if given, runs before every step (the grader's egress watch)."""
    budget = config.get("grader_budget_s")
    image_cost = float(config.get("image_cost_s", 0.1))
    clock = Clock() if clock is None else clock

    def over():
        return budget is not None and clock.s > budget

    lock = IdleAwareProbeLock(None, rate=config["probe_rate"], pass_fraction=config["probe_pass_fraction"],
                              tolerance=1e-4)
    lock.clock = clock
    records = []
    for n, uid, seed in episodes:
        lock.rng = probe_stream(n, seed)
        env = E.RovEnv(units[uid], uid, render=True)
        ep = EP.Episode(env, int(seed))
        rec = {"index": n, "unit": uid, "seed": int(seed), "credit": 0.0, "reason": "ok", "scored": False,
               "sim_fault": False}
        t0 = time.monotonic()
        if over():
            rec.update(reason="not run: controller time budget exhausted", steps=0, wall=0.0)
            records.append(rec)
            continue
        try:
            obs = ep.reset()
            clock.timed(solver.reset)
            t, done = 0, False
            while not done:
                if over():
                    raise SolverAborted("controller time budget exhausted")
                if on_step is not None:
                    on_step()
                action = ask(lock, solver, env, t, obs, uid, truth, clock)
                clock.s += image_cost * images_asked(action)
                if over():                          # this reply (and its frames) used the budget up: not applied
                    raise SolverAborted("controller time budget exhausted")
                obs, done, _info = ep.step(action)
                t += 1
                if env.unstable():
                    rec["sim_fault"] = True
                    raise SolverAborted("simulation unstable")
            sc = ep.score()
            rec.update(credit=float(sc["credit"]), score=sc, scored=True)
        except mujoco.FatalError as exc:
            rec.update(credit=0.0, sim_fault=True, reason="simulator fatal error: {}".format(str(exc)[:160]))
        except (SolverAborted, ValueError, TypeError, OverflowError, KeyError, AttributeError, RecursionError) as exc:
            rec.update(credit=0.0, reason="aborted: {}".format(str(exc)[:160]))
        finally:
            env.close()
        rec.update(steps=int(env.t), wall=round(time.monotonic() - t0, 1))
        if log:
            log("episode {} ({}): credit={:.4f} steps={} {}".format(n, uid, rec["credit"], rec["steps"],
                                                                    rec["reason"]))
        records.append(rec)
    return records, lock


def parts(records):
    """Per scored episode: the fraction of the listed finds recovered intact into the basket, and of those
    fractured."""
    out = {"recovered": [], "fractured": []}
    for r in records:
        sc = r.get("score")
        if not r.get("scored") or not sc:
            continue
        n = max(1, int(sc["n_finds"]))
        out["recovered"].append(sc["recovered"] / float(n))
        out["fractured"].append(sc["fractured"] / float(n))
    return out
