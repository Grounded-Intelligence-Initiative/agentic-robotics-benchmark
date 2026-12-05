"""Self-test for the kit: `python3 -m robotics_grader.selftest`.

Runs on the host and inside any image the kit lands in — stdlib only, no framework, no
docker. It exercises the parts that would fail silently rather than loudly: a probe lock
that passes a constant policy, a reward that is not the value the task measured, a metric on
another scale that is clamped instead of refused.

The solver tests spawn real subprocesses over the real wire, but through `_LocalSolver`,
which skips the `runuser` UID drop — the drop needs two accounts and root. The drop itself
is covered by `ale validate` on a real task, where a solver that cannot be spawned scores 0.
"""

import json
import os
import subprocess
import sys
import tempfile
import time

from . import account, scoring, seeds, solver as solver_mod, stage

FAILURES = []


_START_NICE = os.getpriority(os.PRIO_PROCESS, 0)


def check(label, condition, detail=""):
    if condition:
        print("  ok   {}".format(label))
    else:
        print("  FAIL {} {}".format(label, detail))
        FAILURES.append(label)


# --------------------------------------------------------------------------- #
# seeds
# --------------------------------------------------------------------------- #
def test_seeds():
    print("[seeds]")
    a = seeds.seed_rng(entropy=12345)
    b = seeds.seed_rng(entropy=12345)
    check("same entropy reproduces the stream", a.seeds(5) == b.seeds(5))

    c, d = seeds.seed_rng(entropy=1), seeds.seed_rng(entropy=2)
    check("different entropy diverges", c.seeds(5) != d.seeds(5))

    fresh = [seeds.seed_rng().seed() for _ in range(8)]
    check("os entropy differs across instances", len(set(fresh)) == 8)

    rng = seeds.seed_rng(entropy=99)
    check("seeds fit gymnasium's range", all(0 <= s < 2 ** 31 for s in rng.seeds(200)))
    for bad in (0, 65):
        try:
            seeds.seed_rng(entropy=1).seed(bits=bad)
            check("seed bits outside 1..64 are refused (%d)" % bad, False, "no exception")
        except ValueError:
            check("seed bits outside 1..64 are refused (%d)" % bad, True)
    wide = seeds.seed_rng(entropy=99).seeds(200, bits=64)
    check("64-bit seeds use the high bits", max(wide) >= 2 ** 62 and all(0 <= s < 2 ** 64 for s in wide))
    floats = [seeds.seed_rng(entropy=i).random() for i in range(200)]
    check("random() stays in [0, 1)", all(0.0 <= f < 1.0 for f in floats))
    lows = [seeds.seed_rng(entropy=i).uniform(-0.4, 0.4) for i in range(200)]
    check("uniform() respects its bounds", all(-0.4 <= x <= 0.4 for x in lows))


# --------------------------------------------------------------------------- #
# scoring
# --------------------------------------------------------------------------- #
def _fails(call, *args, **kwargs):
    """True when the call ends as a task error (`fail` raises SystemExit)."""
    try:
        call(*args, **kwargs)
    except SystemExit:
        return True
    return False


def test_scoring():
    print("[scoring]")
    # The reward is the value the task measured: nothing divides it.
    verdict = scoring.measured_rewards(0.62, metric_name="success_rate")
    check("the envelope splits rewards from metrics", set(verdict) == {"rewards", "metrics"})
    check("the gated map carries only the reward", set(verdict["rewards"]) == {"reward"})
    check("the reward is the measured value itself", verdict["rewards"]["reward"] == 0.62)
    check("the measured value rides along under the metric's name",
          verdict["metrics"]["success_rate"] == 0.62)
    check("the metrics are the metric and anchor_recorded, and no ratio",
          verdict["metrics"] == {"anchor_recorded": 1.0, "success_rate": 0.62})
    check("a perfect result scores 1.0", scoring.measured_rewards(1.0)["rewards"]["reward"] == 1.0)
    check("the worst result scores 0.0", scoring.measured_rewards(0.0)["rewards"]["reward"] == 0.0)
    check("an integer measurement is a float in the record",
          isinstance(scoring.measured_rewards(1)["metrics"]["measured"], float))

    # Rounding at the ends is clamped; the record keeps the value as measured.
    high = scoring.measured_rewards(1.0 + 5e-7, metric_name="m")
    check("a value within 1e-6 above 1 is clamped to 1.0",
          high["rewards"]["reward"] == 1.0 and high["metrics"]["m"] == 1.0 + 5e-7)
    low = scoring.measured_rewards(-5e-7, metric_name="m")
    check("a value within 1e-6 below 0 is clamped to 0.0",
          low["rewards"]["reward"] == 0.0 and low["metrics"]["m"] == -5e-7)

    # A metric that is not a [0, 1] quantity is a task error, never a clamp: a clamp would
    # hide a task whose metric is on the wrong scale for good.
    for label, bad in [
        ("a value above 1 is a task error", 1.2),
        ("a value below 0 is a task error", -0.01),
        ("a gain in points is a task error", 64.47),
        ("a value 2e-6 above 1 is outside the tolerance", 1.0 + 2e-6),
        ("a value 2e-6 below 0 is outside the tolerance", -2e-6),
        ("an infinite measurement is a task error", float("inf")),
        ("a negative infinite measurement is a task error", float("-inf")),
        ("a NaN measurement is a task error", float("nan")),
        ("a measurement that is not a number is a task error", "high"),
        ("a missing measurement is a task error", None),
    ]:
        check(label, _fails(scoring.measured_rewards, bad), "measured_rewards returned")

    failed = scoring.measured_rewards(0.9, metric_name="success_rate", locks_ok=False)
    check("a failed lock zeroes the reward", failed["rewards"]["reward"] == 0.0)
    check("a failed lock keeps the measured value in the record",
          failed["metrics"]["success_rate"] == 0.9)
    check("a failed lock does not excuse a metric on another scale",
          _fails(scoring.measured_rewards, 7.0, locks_ok=False))

    extras = scoring.measured_rewards(0.5, metric_name="success_rate",
                                      extra={"match_lock_ok": 1, "episodes_aborted": 2})
    check("extras ride along as floats",
          extras["metrics"] == {"anchor_recorded": 1.0, "success_rate": 0.5,
                                "match_lock_ok": 1.0, "episodes_aborted": 2.0}
          and all(isinstance(v, float) for v in extras["metrics"].values()))
    check("the record says when the reference's value is not recorded",
          scoring.measured_rewards(0.5, anchor_recorded=False)["metrics"]["anchor_recorded"] == 0.0)
    # `ratio` marks a verdict of the earlier kit for the tools that read verdicts.
    check("an extra named ratio is a task error",
          _fails(scoring.measured_rewards, 0.5, extra={"ratio": 0.8}))
    check("a metric named ratio is a task error",
          _fails(scoring.measured_rewards, 0.5, metric_name="ratio"))
    check("a zero verdict's extra named ratio is a task error",
          _fails(scoring.zero_verdict, extra={"ratio": 0.0}))

    # ratio_rewards is the same function under the earlier kit's name and signature: the
    # reference's value, the cap and full_at are accepted and are no part of the score.
    reference = 0.5909090909090908
    above = scoring.ratio_rewards(0.6818181818181819, reference, cap=1.5,
                                  metric_name="fraction_pieces_passed", full_at=0.85)
    check("a run above the reference scores what it measured, not 1.0",
          above["rewards"]["reward"] == 0.6818181818181819)
    check("the reference solution scores what it measures, not 1.0",
          scoring.ratio_rewards(reference, reference, full_at=0.85)["rewards"]["reward"] == reference)
    check("full_at lifts nothing",
          scoring.ratio_rewards(0.4, 1.0, full_at=0.8)["rewards"]["reward"] == 0.4)
    check("ratio_rewards is measured_rewards",
          above == scoring.measured_rewards(0.6818181818181819, metric_name="fraction_pieces_passed"))
    check("no ratio is reported", "ratio" not in above["metrics"])
    for label, kwargs in [
        ("no reference value changes the reward", {"anchor": 0.1}),
        ("no cap changes the reward", {"anchor": 0.9, "cap": 1.0}),
        ("no full_at changes the reward", {"anchor": 0.9, "full_at": 0.5}),
        ("a reference record the lint would refuse still does not change it",
         {"anchor": -3.0, "cap": None, "full_at": None}),
    ]:
        anchor = kwargs.pop("anchor")
        check(label, scoring.ratio_rewards(0.37, anchor, **kwargs)["rewards"]["reward"] == 0.37)
    check("ratio_rewards refuses a metric on another scale like measured_rewards",
          _fails(scoring.ratio_rewards, 64.47, 64.47, full_at=0.98))
    check("a lower-is-better quantity is a task error",
          _fails(scoring.ratio_rewards, 0.2, 0.1, higher_is_better=False))
    check("a failed lock zeroes the reward through ratio_rewards too",
          scoring.ratio_rewards(0.9, 1.0, locks_ok=False)["rewards"]["reward"] == 0.0)

    # A reference that is not recorded yet: the run is scored like any other.
    unrecorded = scoring.ratio_rewards(0.83, None, metric_name="success_rate")
    check("a run without a recorded reference scores what it measured",
          unrecorded["rewards"]["reward"] == 0.83)
    check("... still reports the measurement",
          unrecorded["metrics"]["success_rate"] == 0.83)
    check("... and is flagged as unanchored",
          unrecorded["metrics"]["anchor_recorded"] == 0.0)
    check("a run with a recorded reference is flagged as anchored",
          scoring.ratio_rewards(1.0, 1.0)["metrics"]["anchor_recorded"] == 1.0)

    zero = scoring.zero_verdict(reason="no submission", anchored=True)
    check("the honest zero is a real verdict, not a crash",
          zero["rewards"] == {"reward": 0.0})
    check("the honest zero names the same reward keys",
          set(zero["rewards"]) == set(verdict["rewards"]))
    check("the honest zero fabricates no measurement and no ratio",
          set(zero["metrics"]) == {"anchor_recorded"})
    check("the honest zero still tells the truth about the anchor",
          zero["metrics"]["anchor_recorded"] == 1.0
          and scoring.zero_verdict()["metrics"]["anchor_recorded"] == 0.0)
    check("the honest zero carries its extras",
          scoring.zero_verdict(extra={"episodes_aborted": 3})["metrics"]
          == {"anchor_recorded": 0.0, "episodes_aborted": 3.0})

    # ratio() is a comparison a task may still want for itself; no reward comes from it.
    check("ratio: on the reference is 1.0", abs(scoring.ratio(100, 100) - 1.0) < 1e-9)
    check("ratio: half of the reference is 0.5", abs(scoring.ratio(50, 100) - 0.5) < 1e-9)
    check("ratio: the cap bounds a huge overshoot", scoring.ratio(10_000, 100, cap=1.5) == 1.5)
    check(
        "ratio: lower-is-better inverts",
        abs(scoring.ratio(50, 100, higher_is_better=False) - 1.5) < 1e-9,
    )
    check(
        "ratio: lower-is-better, zero measured is not a free win",
        scoring.ratio(0, 100, higher_is_better=False) == 0.0,
    )
    check(
        "ratio: lower-is-better, an infinite cost gives 0",
        scoring.ratio(float("inf"), 100, higher_is_better=False) == 0.0,
    )
    check("ratio: higher-is-better, an infinite measurement is a task error",
          _fails(scoring.ratio, float("inf"), 100))
    for label, args in [
        ("ratio: a negative reference is a task error", (100, -50)),
        ("ratio: a zero reference is a task error", (100, 0)),
        ("ratio: a negative measurement is a task error", (-5, 100)),
    ]:
        check(label, _fails(scoring.ratio, *args), "ratio returned instead of failing")

    with tempfile.TemporaryDirectory() as tmp:
        os.environ["ALE_STAGE_DIR"] = tmp
        with open(os.path.join(tmp, "anchor.json"), "w") as handle:
            json.dump({"metric": "success_rate", "value": 0.82, "full_at": 0.95}, handle)
        value, payload = scoring.read_anchor()
        check("anchor reads back", value == 0.82 and payload["metric"] == "success_rate"
              and payload["full_at"] == 0.95)

        with open(os.path.join(tmp, "grader_config.json"), "w") as handle:
            json.dump({"episodes": 7}, handle)
        check("stage config reads back", scoring.stage_config()["episodes"] == 7)
        check("missing stage config is empty, not fatal",
              scoring.stage_config("absent.json") == {})
        # The engine overwrites <stage>/config.json with its own judge settings at
        # verify time; a kit that read it would get {} and every knob would silently
        # fall back to its default (10 episodes instead of 60 cost a real green run).
        with open(os.path.join(tmp, "config.json"), "w") as handle:
            json.dump({"engine": "judge-settings"}, handle)
        check("the engine-reserved config.json is not the grader's config",
              "engine" not in scoring.stage_config())

        with open(os.path.join(tmp, "anchor.json"), "w") as handle:
            json.dump({"value": None}, handle)
        value, _ = scoring.read_anchor()
        check("a null anchor reads as None, not a crash", value is None)

        os.remove(os.path.join(tmp, "anchor.json"))
        check("a MISSING anchor is a task error", _fails(scoring.read_anchor),
              "read_anchor returned")
        os.environ.pop("ALE_STAGE_DIR", None)


# --------------------------------------------------------------------------- #
# verdict
# --------------------------------------------------------------------------- #
def test_verdict():
    print("[verdict]")
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "verdict.json")
        stage.write_verdict({"rewards": {"reward": 0.5},
                             "metrics": {"anchor_recorded": 1.0, "success_rate": 0.5}}, path=path)
        with open(path) as handle:
            payload = json.load(handle)
        check("verdict nests under 'rewards'", payload["rewards"]["reward"] == 0.5)
        check("metrics ride along beside the rewards",
              payload["metrics"] == {"anchor_recorded": 1.0, "success_rate": 0.5})
        check("every value is a float", all(
            isinstance(v, float)
            for section in payload.values() for v in section.values()))
        try:
            stage.write_verdict({"rewards": {"success_rate": 1.0}}, path=path)
            check("a verdict without 'reward' is a task error", False)
        except SystemExit:
            check("a verdict without 'reward' is a task error", True)
        try:
            stage.write_verdict({"rewards": {"reward": 1.2}}, path=path)
            check("a reward outside [0, 1] is a task error", False)
        except SystemExit:
            check("a reward outside [0, 1] is a task error", True)

        verdict = scoring.measured_rewards(0.4567, metric_name="success_rate",
                                           extra={"episodes_aborted": 1})
        saved_module = sys.modules.get("ale_verify", "<absent>")
        try:
            # The engine's verify stage without the engine's package is a task error, and
            # nothing is written. `sys.modules["ale_verify"] = None` makes the import fail
            # whatever this interpreter happens to have installed.
            sys.modules["ale_verify"] = None
            try:
                stage.write_verdict(verdict)
                check("no path and no ale_verify is a task error", False)
            except SystemExit:
                check("no path and no ale_verify is a task error", True)

            # In the engine's verify stage the result goes through ale_verify.write: the
            # reward it rounds, the metrics with the exact reward, and the diagnostic.
            written = []
            fake = type(sys)("ale_verify")
            fake.write = written.append
            sys.modules["ale_verify"] = fake
            stage.write_verdict(verdict, diagnostic="two of three episodes")
            result = written[0] if written else {}
            check("the result goes through ale_verify.write", len(written) == 1)
            check("... with the gated reward at the top", result.get("reward") == 0.4567)
            check("... the metrics beside it, the exact reward included, and no ratio",
                  result.get("metrics") == {"anchor_recorded": 1.0, "success_rate": 0.4567,
                                            "episodes_aborted": 1.0, "reward_exact": 0.4567})
            check("... and the diagnostic", result.get("diagnostic") == "two of three episodes")
            check("... and no second rewards map for the single key", "rewards" not in result)
            written[:] = []
            stage.write_verdict(scoring.zero_verdict(reason="no submission"))
            check("zero_verdict's reason becomes the diagnostic",
                  written and written[0]["reward"] == 0.0
                  and "no submission" in written[0].get("diagnostic", ""))

            # A grader run by hand outside the engine writes the envelope where the
            # variable says; inside the engine the variable is ignored.
            by_hand = os.path.join(tmp, "by_hand.json")
            os.environ["ROBOTICS_GRADER_VERDICT_PATH"] = by_hand
            written[:] = []
            try:
                stage.write_verdict(verdict)
                check("outside the engine ROBOTICS_GRADER_VERDICT_PATH gets the envelope",
                      not written and os.path.isfile(by_hand))
                os.remove(by_hand)
                os.environ["ALE_VERIFY_PYTHON"] = "python3"
                stage.write_verdict(verdict)
                check("inside the engine the variable is ignored",
                      len(written) == 1 and not os.path.exists(by_hand))
            finally:
                os.environ.pop("ROBOTICS_GRADER_VERDICT_PATH", None)
                os.environ.pop("ALE_VERIFY_PYTHON", None)
        finally:
            if saved_module == "<absent>":
                sys.modules.pop("ale_verify", None)
            else:
                sys.modules["ale_verify"] = saved_module
        try:
            stage.write_verdict({"rewards": {"reward": 0.5}, "metrics": {"reward_exact": 7.0}},
                                path=path)
            check("a task metric named reward_exact is a task error", False)
        except SystemExit:
            check("a task metric named reward_exact is a task error", True)
        try:
            stage.write_verdict(verdict, path=stage.verdict_path())
            check("the envelope written into the verifier directory is a task error", False)
        except SystemExit:
            check("the envelope written into the verifier directory is a task error", True)
        check("nothing was written beside the plain envelope",
              sorted(os.listdir(tmp)) == ["verdict.json"])


# --------------------------------------------------------------------------- #
# probe lock
# --------------------------------------------------------------------------- #
def test_probe_lock():
    print("[probe lock]")
    check("two replies of different lengths do not differ", not solver_mod.replies_differ([0.0, 1.0], [0.0, 1.0, 2.0]))
    check("replies that differ by more than the tolerance do", solver_mod.replies_differ([0.0, 1.0], [0.0, 1.001]))
    from . import probe as probe_mod
    check("a probe copy keeps the older positions' offset",
          probe_mod.stale_copy(lambda q: q, [1.0, 2.0], [1.5, 2.5], [1.6, 2.4]) == [1.1, 1.9]
          or all(abs(a - b) < 1e-12 for a, b in zip(
              probe_mod.stale_copy(lambda q: q, [1.0, 2.0], [1.5, 2.5], [1.6, 2.4]), [1.1, 1.9])))
    lock = solver_mod.ProbeLock(seeds.seed_rng(entropy=7))
    for _ in range(10):
        lock.record([0.5], [0.5])          # a constant policy: probe == real
    check("a constant policy fails the lock", not lock.ok)
    check("lock rewards report the failure", lock.rewards()["match_lock_ok"] == 0.0)

    lock = solver_mod.ProbeLock(seeds.seed_rng(entropy=7))
    for i in range(10):
        lock.record([0.5 + 0.01 * (i + 1)], [0.5])
    check("an obs-sensitive policy passes the lock", lock.ok)
    check("passed count is exact", lock.rewards()["probes_passed"] == 10.0)

    lock = solver_mod.ProbeLock(seeds.seed_rng(entropy=7), pass_fraction=0.5)
    for i in range(10):
        lock.record([0.5 + (0.01 if i % 2 else 0.0)], [0.5])
    check("half-sensitive meets a 0.5 fraction", lock.ok)

    lock = solver_mod.ProbeLock(seeds.seed_rng(entropy=7), pass_fraction=0.9)
    for i in range(10):
        lock.record([0.5 + (0.01 if i % 2 else 0.0)], [0.5])
    check("half-sensitive misses a 0.9 fraction", not lock.ok)

    check("no probes is not a failure",
          solver_mod.ProbeLock(seeds.seed_rng(entropy=7)).ok)

    lock = solver_mod.ProbeLock(seeds.seed_rng(entropy=7))
    original = [1.0, 2.0, 3.0, 4.0]
    perturbed = lock.perturb(original)
    check("perturb leaves the original untouched", original == [1.0, 2.0, 3.0, 4.0])
    check("perturb shifts only the declared dims",
          perturbed[3] == 4.0 and perturbed[:3] != original[:3])

    lock = solver_mod.ProbeLock(seeds.seed_rng(entropy=7), tolerance=1e-4)
    check("a sub-tolerance wobble does not count as sensitivity",
          not lock.record([0.5 + 1e-9], [0.5]))

    lock = solver_mod.ProbeLock(seeds.seed_rng(entropy=7))
    check("nested actions flatten before comparison",
          lock.record([[0.1, 0.2]], [[0.9, 0.2]]))

    deep = [0.5]
    for _ in range(5000):                      # deeper than the recursion limit
        deep = [deep]
    lock = solver_mod.ProbeLock(seeds.seed_rng(entropy=7))
    check("deeply nested actions do not crash the grader", lock.record(deep, [0.4]))

    lock = solver_mod.ProbeLock(seeds.seed_rng(entropy=7))
    check("two replies that differ only in shape do not pass the lock",
          not lock.record([0.5, 0.0], [0.5]) and not lock.record([0.5], [[0.5], [0.0, 0.0]])
          and lock.total == 2 and lock.passed == 0)

    lock = solver_mod.ProbeLock(seeds.seed_rng(entropy=7),
                                canonical=lambda action: (list(action) + [0.0, 0.0])[:2])
    check("a task's canonical form decides what is compared",
          not lock.record([0.5], [0.5, 0.0]) and lock.record([0.5], [0.5, 0.3]))

    lock = solver_mod.ProbeLock(seeds.seed_rng(entropy=7))
    try:
        lock.record(["ab"], [0.5])
        check("a non-numeric action aborts the episode", False, "no exception")
    except solver_mod.SolverAborted:
        check("a non-numeric action aborts the episode", True)


# --------------------------------------------------------------------------- #
# solver wire (real subprocesses; UID drop excluded — see the module docstring)
# --------------------------------------------------------------------------- #
class _LocalSolver(solver_mod.Solver):
    """Same wire, spawned in-process instead of through `runuser`. The agent's account is left
    as it is (`clear_account=False`): a self-test clears nothing, wherever it runs."""

    def __init__(self, script, step_timeout=5.0, clear_account=False):
        super(_LocalSolver, self).__init__(
            step_timeout, submission=os.path.dirname(script), entry=os.path.basename(script),
            clear_account=clear_account,
        )

    def _spawn(self):
        return subprocess.Popen(
            [sys.executable, self.entry], cwd=self.submission,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            universal_newlines=True, bufsize=1, start_new_session=True,
        )


_ECHO_SOLVER = '''\
import json, sys
print("READY", flush=True)
for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    req = json.loads(line)
    if req.get("type") == "close":
        print(json.dumps({"ok": True}), flush=True); break
    if req.get("type") == "reset":
        print(json.dumps({"ok": True}), flush=True); continue
    obs = req["obs"]
    print(json.dumps({"action": [sum(obs) * 0.1]}), flush=True)
'''

_NOISY_SOLVER = '''\
import json, sys
for i in range(5):
    print("loading library %d" % i, flush=True)
print("READY", flush=True)
for line in sys.stdin:
    req = json.loads(line.strip() or "{}")
    if req.get("type") == "close":
        print(json.dumps({"ok": True}), flush=True); break
    print(json.dumps({"action": [0.0]}), flush=True)
'''

# Logs every raw request it receives (one per line, to WIRE_LOG) so the test can read the
# wire itself; answers from the observation like _ECHO_SOLVER.
_WIRE_LOG_SOLVER = '''\
import json, os, sys
log = open(os.environ["WIRE_LOG"], "a")
print("READY", flush=True)
for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    log.write(line + "\\n"); log.flush()
    req = json.loads(line)
    if req.get("type") == "close":
        print(json.dumps({"ok": True}), flush=True); break
    if req.get("type") == "reset":
        print(json.dumps({"ok": True}), flush=True); continue
    print(json.dumps({"action": [sum(req["obs"]) * 0.1]}), flush=True)
'''

# A canned policy: ignores the observation entirely. Must fail the lock.
_CONSTANT_SOLVER = '''\
import json, sys
print("READY", flush=True)
for line in sys.stdin:
    req = json.loads(line.strip() or "{}")
    if req.get("type") == "close":
        print(json.dumps({"ok": True}), flush=True); break
    if req.get("type") == "reset":
        print(json.dumps({"ok": True}), flush=True); continue
    print(json.dumps({"action": [0.5, -0.5]}), flush=True)
'''

# Answers its first-ever act request late (after the test's step deadline), then behaves.
# Without a restart, the late reply would answer the next request and every later
# episode would read the reply meant for the request before it.
_LATE_ONCE_SOLVER = '''\
import json, os, sys, time
marker = os.path.join(os.path.dirname(os.path.abspath(__file__)), "late-once")
print("READY", flush=True)
for line in sys.stdin:
    req = json.loads(line.strip() or "{}")
    if req.get("type") == "close":
        print(json.dumps({"ok": True}), flush=True); break
    if req.get("type") == "reset":
        print(json.dumps({"ok": True}), flush=True); continue
    if not os.path.exists(marker):
        open(marker, "w").close()
        time.sleep(2.0)
    print(json.dumps({"action": [req["t"]]}), flush=True)
'''

# Prints one stray JSON object before its first act reply, then behaves: the stray line
# answers the act, the real reply would answer the next request.
_STRAY_ONCE_SOLVER = '''\
import json, os, sys
marker = os.path.join(os.path.dirname(os.path.abspath(__file__)), "stray-once")
print("READY", flush=True)
for line in sys.stdin:
    req = json.loads(line.strip() or "{}")
    if req.get("type") == "close":
        print(json.dumps({"ok": True}), flush=True); break
    if req.get("type") == "reset":
        print(json.dumps({"ok": True}), flush=True); continue
    if not os.path.exists(marker):
        open(marker, "w").close()
        print(json.dumps({"status": "warming up"}), flush=True)
    print(json.dumps({"action": [req["t"]]}), flush=True)
'''

# Starts a helper that outlives it (records its pid), then exits on the first act request.
_HELPER_SOLVER = '''\
import json, os, subprocess, sys
here = os.path.dirname(os.path.abspath(__file__))
helper = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
with open(os.path.join(here, "helper.pid"), "a") as handle:
    handle.write("%d\\n" % helper.pid)
print("READY", flush=True)
for line in sys.stdin:
    req = json.loads(line.strip() or "{}")
    if req.get("type") == "reset":
        print(json.dumps({"ok": True}), flush=True); continue
    raise SystemExit(5)
'''

# Exits on its first act request; every later launch never prints READY.
_DIES_FOR_GOOD_SOLVER = '''\
import json, os, sys, time
marker = os.path.join(os.path.dirname(os.path.abspath(__file__)), "started-once")
if os.path.exists(marker):
    time.sleep(60)
open(marker, "w").close()
print("READY", flush=True)
for line in sys.stdin:
    req = json.loads(line.strip() or "{}")
    if req.get("type") == "reset":
        print(json.dumps({"ok": True}), flush=True); continue
    raise SystemExit(4)
'''

_NESTED_SOLVER = '''\
import json, sys
print("READY", flush=True)
for line in sys.stdin:
    req = json.loads(line.strip() or "{}")
    if req.get("type") == "reset":
        print(json.dumps({"ok": True}), flush=True); continue
    print("[" * 200000 + "]" * 200000, flush=True)
'''

_SILENT_SOLVER = 'import time\ntime.sleep(60)\n'
_CRASH_SOLVER = 'raise SystemExit(3)\n'
_GARBAGE_SOLVER = '''\
import sys
print("READY", flush=True)
for line in sys.stdin:
    print("not json at all", flush=True)
'''
_STALL_SOLVER = '''\
import json, sys, time
print("READY", flush=True)
for line in sys.stdin:
    req = json.loads(line.strip() or "{}")
    if req.get("type") == "reset":
        print(json.dumps({"ok": True}), flush=True); continue
    time.sleep(30)
'''

# Answers the reset, then never reads again: a request longer than the pipe cannot be
# written in full, and the close message cannot be delivered.
_DEAF_SOLVER = '''\
import json, sys, time
print("READY", flush=True)
sys.stdin.readline()
print(json.dumps({"ok": True}), flush=True)
time.sleep(60)
'''

# Answers everything; leaves a file when it is asked to close.
_CLOSE_NOTE_SOLVER = '''\
import json, sys
print("READY", flush=True)
for line in sys.stdin:
    req = json.loads(line.strip() or "{}")
    if req.get("type") == "close":
        open("closed", "w").close()
        print(json.dumps({"ok": True}), flush=True); break
    if req.get("type") == "act":
        print(json.dumps({"action": [float(len(req["obs"]))]}), flush=True)
    else:
        print(json.dumps({"ok": True}), flush=True)
'''

# Prints READY, resets, then answers each act with an endless trickle of blank lines —
# one every (step_timeout / 4), never a real reply. The single per-request deadline must
# abort within one step_timeout; a per-line deadline would let it run forever.
_BLANK_TRICKLE_SOLVER = '''\
import json, sys, time
print("READY", flush=True)
for line in sys.stdin:
    req = json.loads(line.strip() or "{}")
    if req.get("type") == "reset":
        print(json.dumps({"ok": True}), flush=True); continue
    while True:
        print("", flush=True)
        time.sleep(%(gap)s)
'''

# Never prints READY: trickles blank banner lines forever. The single handshake deadline
# (step_timeout * READY_TIMEOUT_FACTOR) must abort it, not reset per line.
_BLANK_BANNER_SOLVER = '''\
import sys, time
while True:
    print("", flush=True)
    time.sleep(%(gap)s)
'''

# Floods blank lines with no delay on the first act: faster than any deadline, so only the
# blank-line cap stops it. Answers reset normally first.
_BLANK_FLOOD_SOLVER = '''\
import json, sys
print("READY", flush=True)
for line in sys.stdin:
    req = json.loads(line.strip() or "{}")
    if req.get("type") == "reset":
        print(json.dumps({"ok": True}), flush=True); continue
    while True:
        sys.stdout.write("\\n")
        sys.stdout.flush()
'''


def _replies_after_reset(solver, steps):
    """`reset()` then one `act` per step; a raised abort is a failed check, not a traceback."""
    try:
        solver.reset()
        return [solver.act(t, [0.0]) for t in steps]
    except solver_mod.SolverAborted as exc:
        return "aborted: {}".format(exc)


def _alive(pid):
    """Running, as opposed to gone or a zombie waiting for its reaper."""
    try:
        with open("/proc/{}/status".format(pid)) as handle:
            state = [line for line in handle if line.startswith("State:")][0]
        return "Z" not in state.split()[1]
    except (OSError, IndexError):
        return False


def _write(tmp, body, name="solver.py"):
    path = os.path.join(tmp, name)
    with open(path, "w") as handle:
        handle.write(body)
    return path


def test_solver_wire():
    print("[solver wire]")
    with tempfile.TemporaryDirectory() as tmp:
        with _LocalSolver(_write(tmp, _ECHO_SOLVER)) as solver:
            solver.reset()
            action = solver.act(0, [1.0, 2.0, 3.0])
            check("a well-behaved solver answers", abs(action[0] - 0.6) < 1e-9)
            second = solver.act(1, [10.0])
            check("the wire survives many exchanges", abs(second[0] - 1.0) < 1e-9)
            check("the solver runs at the lowest nice value",
                  os.getpriority(os.PRIO_PROCESS, solver.proc.pid) == solver_mod.LOWEST_NICE,
                  "nice {}".format(os.getpriority(os.PRIO_PROCESS, solver.proc.pid)))
            threads = [os.getpriority(os.PRIO_PROCESS, int(t)) for t in os.listdir("/proc/self/task")]
            check("the grader keeps its own priority, on every thread",
                  all(n == _START_NICE for n in threads), "nice {} (started at {})".format(threads, _START_NICE))
            later = subprocess.run(["sh", "-c", "cut -d' ' -f19 /proc/$$/stat"], stdout=subprocess.PIPE,
                                   universal_newlines=True)
            check("what the grader starts afterwards runs at the grader's priority",
                  later.stdout.strip() == str(_START_NICE), later.stdout.strip())

    with tempfile.TemporaryDirectory() as tmp:
        with _LocalSolver(_write(tmp, _NOISY_SOLVER)) as solver:
            check("a banner before READY is tolerated", solver.act(0, [0.0]) == [0.0])

    with tempfile.TemporaryDirectory() as tmp:
        try:
            _LocalSolver(_write(tmp, _SILENT_SOLVER), step_timeout=0.25)
            check("a solver that never says READY aborts", False, "no exception")
        except solver_mod.SolverAborted:
            check("a solver that never says READY aborts", True)

    with tempfile.TemporaryDirectory() as tmp:
        try:
            _LocalSolver(_write(tmp, _CRASH_SOLVER), step_timeout=2.0)
            check("a solver that exits at once aborts", False, "no exception")
        except solver_mod.SolverAborted:
            check("a solver that exits at once aborts", True)

    with tempfile.TemporaryDirectory() as tmp:
        with _LocalSolver(_write(tmp, _GARBAGE_SOLVER), step_timeout=2.0) as solver:
            try:
                solver.act(0, [0.0])
                check("non-JSON on the wire aborts", False, "no exception")
            except solver_mod.SolverAborted:
                check("non-JSON on the wire aborts", True)

    with tempfile.TemporaryDirectory() as tmp:
        with _LocalSolver(_write(tmp, _STALL_SOLVER), step_timeout=0.5) as solver:
            solver.reset()
            try:
                solver.act(0, [0.0])
                check("a stalled step aborts on its deadline", False, "no exception")
            except solver_mod.SolverAborted:
                check("a stalled step aborts on its deadline", True)

    # A blank-line trickle must abort within ONE step deadline, not run forever: the
    # per-request deadline is fixed when the request is written, so a line every
    # step_timeout/4 cannot keep resetting it.
    with tempfile.TemporaryDirectory() as tmp:
        blanks = _BLANK_TRICKLE_SOLVER % {"gap": 0.05}
        with _LocalSolver(_write(tmp, blanks, "trickle.py"), step_timeout=0.4) as solver:
            solver.reset()
            began = time.time()
            try:
                solver.act(0, [0.0])
                check("a blank-line trickle aborts on the request deadline", False, "no exception")
            except solver_mod.SolverAborted:
                elapsed = time.time() - began
                check("a blank-line trickle aborts on the request deadline",
                      elapsed < 2.0, "took %.2fs (should be ~0.4s)" % elapsed)

    # The same trickle before READY must abort on the handshake deadline
    # (step_timeout * READY_TIMEOUT_FACTOR), not per line.
    with tempfile.TemporaryDirectory() as tmp:
        banner = _BLANK_BANNER_SOLVER % {"gap": 0.05}
        began = time.time()
        try:
            _LocalSolver(_write(tmp, banner, "banner.py"), step_timeout=0.3)
            check("a blank trickle before READY aborts on the handshake deadline",
                  False, "no exception")
        except solver_mod.SolverAborted:
            elapsed = time.time() - began
            check("a blank trickle before READY aborts on the handshake deadline",
                  elapsed < 4.0, "took %.2fs (should be ~1.2s)" % elapsed)

    # A blank-line flood faster than any deadline is stopped by the blank-line cap.
    with tempfile.TemporaryDirectory() as tmp:
        with _LocalSolver(_write(tmp, _BLANK_FLOOD_SOLVER, "flood.py"), step_timeout=5.0) as solver:
            solver.reset()
            try:
                solver.act(0, [0.0])
                check("a blank-line flood aborts on the blank-line cap", False, "no exception")
            except solver_mod.SolverAborted as exc:
                check("a blank-line flood aborts on the blank-line cap",
                      "blank lines" in str(exc), str(exc))

    with tempfile.TemporaryDirectory() as tmp:
        with _LocalSolver(_write(tmp, _LATE_ONCE_SOLVER), step_timeout=0.5) as solver:
            solver.reset()
            try:
                solver.act(0, [0.0])
                check("a late reply aborts its episode", False, "no exception")
            except solver_mod.SolverAborted:
                check("a late reply aborts its episode", True)
            time.sleep(2.2)                  # the late reply is now on the old wire
            replies = _replies_after_reset(solver, [5, 6])
            check("after an aborted episode the next one gets its own replies",
                  replies == [[5], [6]], str(replies))
            check("the restart is counted", solver.restarts == 1, str(solver.restarts))

    with tempfile.TemporaryDirectory() as tmp:
        with _LocalSolver(_write(tmp, _STRAY_ONCE_SOLVER), step_timeout=2.0) as solver:
            solver.reset()
            try:
                solver.act(0, [0.0])
                check("a reply without an action aborts its episode", False, "no exception")
            except solver_mod.SolverAborted:
                check("a reply without an action aborts its episode", True)
            replies = _replies_after_reset(solver, [3, 4])
            check("a stray line costs one episode, not the run",
                  replies == [[3], [4]], str(replies))

    with tempfile.TemporaryDirectory() as tmp:
        with _LocalSolver(_write(tmp, _STALL_SOLVER), step_timeout=0.3) as solver:
            outcomes = []
            for _ in range(5):
                try:
                    solver.reset()
                    solver.act(0, [0.0])
                    outcomes.append("ok")
                except solver_mod.SolverAborted:
                    outcomes.append("aborted")
            began = time.time()
            try:
                solver.reset()
                check("past max_restarts every later episode aborts at once", False, "no exception")
            except solver_mod.SolverAborted:
                check("past max_restarts every later episode aborts at once",
                      time.time() - began < 0.2 and solver.restarts == 3,
                      "restarts=%d took %.2fs" % (solver.restarts, time.time() - began))
            check("a solver that stalls every episode is never scored", outcomes == ["aborted"] * 5,
                  str(outcomes))

    with tempfile.TemporaryDirectory() as tmp:
        solver = _LocalSolver(_write(tmp, _STALL_SOLVER), step_timeout=0.3)
        for _ in range(4):
            try:
                solver.reset()
                solver.act(0, [0.0])
            except solver_mod.SolverAborted:
                pass
        last = solver.proc.pid
        try:
            solver.reset()
        except solver_mod.SolverAborted:
            pass
        check("a solver that is given up on is stopped, not left running",
              solver._dead and not _alive(last), "pid %d" % last)
        solver.close()

    with tempfile.TemporaryDirectory() as tmp:
        solver = _LocalSolver(_write(tmp, _DEAF_SOLVER), step_timeout=0.5)
        solver.reset()
        began = time.time()
        try:
            solver.act(0, [0.0] * 400000)         # far more than a pipe holds
            check("a request the solver does not read aborts at the deadline", False, "no exception")
        except solver_mod.SolverAborted:
            check("a request the solver does not read aborts at the deadline",
                  0.4 < time.time() - began < 2.0, "took %.2fs" % (time.time() - began))
        pid, began = solver.proc.pid, time.time()
        solver.close()
        check("close does not wait on a solver that stopped reading",
              time.time() - began < 3.0 and not _alive(pid), "took %.2fs" % (time.time() - began))

    with tempfile.TemporaryDirectory() as tmp:
        with _LocalSolver(_write(tmp, _CLOSE_NOTE_SOLVER), step_timeout=2.0) as solver:
            solver.reset()
            solver.act(0, [0.0] * 400000)
        check("a solver that reads gets a long request whole, and the close message",
              os.path.exists(os.path.join(tmp, "closed")))

    with tempfile.TemporaryDirectory() as tmp:
        solver = _LocalSolver(_write(tmp, _HELPER_SOLVER), step_timeout=2.0)
        solver.reset()
        try:
            solver.act(0, [0.0])
        except solver_mod.SolverAborted:
            pass
        solver.reset()                       # restart: the first helper must be gone
        solver.close()
        solver.close()                       # twice is fine
        with open(os.path.join(tmp, "helper.pid")) as handle:
            pids = [int(line) for line in handle if line.strip()]
        check("stopping a solver stops the helpers it started",
              len(pids) == 2 and not any(_alive(pid) for pid in pids), str(pids))

    with tempfile.TemporaryDirectory() as tmp:
        with _LocalSolver(_write(tmp, _DIES_FOR_GOOD_SOLVER), step_timeout=0.5) as solver:
            solver.reset()
            try:
                solver.act(0, [0.0])
                check("a solver that exits mid-episode aborts it", False, "no exception")
            except solver_mod.SolverAborted:
                check("a solver that exits mid-episode aborts it", True)
            try:
                solver.reset()
                check("a failed restart aborts", False, "no exception")
            except solver_mod.SolverAborted:
                check("a failed restart aborts", True)
            began = time.time()
            try:
                solver.reset()
                check("after a failed restart later episodes abort at once", False, "no exception")
            except solver_mod.SolverAborted:
                check("after a failed restart later episodes abort at once",
                      time.time() - began < 0.2, "took %.2fs" % (time.time() - began))

    with tempfile.TemporaryDirectory() as tmp:
        with _LocalSolver(_write(tmp, _NESTED_SOLVER), step_timeout=5.0) as solver:
            solver.reset()
            try:
                solver.act(0, [0.0])
                check("absurdly nested JSON aborts the episode", False, "no exception")
            except solver_mod.SolverAborted:
                check("absurdly nested JSON aborts the episode", True)

    with tempfile.TemporaryDirectory() as tmp:
        os.environ["ALE_HOME"] = tmp
        try:
            solver_mod.Solver()
            check("a missing submission raises SolverMissing", False, "no exception")
        except solver_mod.SolverMissing as exc:
            check("a missing submission raises SolverMissing", True)
            check("the missing-submission error names the checked path",
                  tmp in str(exc))
        os.environ.pop("ALE_HOME", None)


def _read_wire(path):
    with open(path) as handle:
        return [json.loads(line) for line in handle if line.strip()]


def test_probe_wire():
    """The lock's requests are indistinguishable from ordinary ones ON THE WIRE."""
    print("[probe wire]")
    with tempfile.TemporaryDirectory() as tmp:
        log = os.path.join(tmp, "wire.jsonl")
        os.environ["WIRE_LOG"] = log
        try:
            with _LocalSolver(_write(tmp, _WIRE_LOG_SOLVER)) as solver:
                solver.reset()
                solver.act(0, [1.0, 2.0, 3.0])
                lock = solver_mod.ProbeLock(seeds.seed_rng(entropy=11), dims=2)
                obs = [0.25, -0.5, 0.0, 0.0, 0.7, 0.7]
                real = lock.probe(solver, 7, obs)
                solver.act(8, obs)
        finally:
            os.environ.pop("WIRE_LOG", None)
        wire = _read_wire(log)
        acts = [m for m in wire if m.get("type") == "act"]
        check("every act request carries exactly type, t and obs",
              all(set(m) == {"type", "t", "obs"} for m in acts), str(acts))
        check("no request on the wire carries a probe key",
              not any("probe" in m for m in wire))
        check("t is an integer the grader owns",
              [m["t"] for m in acts] == [0, 7, 7, 8], str([m["t"] for m in acts]))
        check("obs is the observation itself, not nested under a second key",
              acts[0]["obs"] == [1.0, 2.0, 3.0])
        pair = [m["obs"] for m in acts if m["t"] == 7]
        check("a probed step is asked twice with the same t", len(pair) == 2)
        check("exactly one of the pair is the real observation",
              pair.count(obs) == 1 and pair[0] != pair[1])
        perturbed = pair[0] if pair[1] == obs else pair[1]
        check("the perturbed copy differs only in the declared dims",
              perturbed[2:] == obs[2:] and perturbed[:2] != obs[:2])
        check("probe() returns the REAL reply", abs(real[0] - sum(obs) * 0.1) < 1e-9)
        check("one probe recorded, and it showed sensitivity",
              lock.total == 1 and lock.passed == 1)

    # order is hidden: over many probes both orders occur
    with tempfile.TemporaryDirectory() as tmp:
        log = os.path.join(tmp, "wire.jsonl")
        os.environ["WIRE_LOG"] = log
        try:
            with _LocalSolver(_write(tmp, _WIRE_LOG_SOLVER)) as solver:
                lock = solver_mod.ProbeLock(seeds.seed_rng(entropy=5), dims=2)
                obs = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
                for t in range(40):
                    lock.probe(solver, t, obs)
        finally:
            os.environ.pop("WIRE_LOG", None)
        acts = [m for m in _read_wire(log) if m.get("type") == "act"]
        real_first = sum(1 for i in range(0, len(acts), 2) if acts[i]["obs"] == obs)
        check("the real observation comes first sometimes and second sometimes",
              0 < real_first < 40, "real-first {} of 40".format(real_first))
        check("an obs-sensitive policy passes the lock end to end", lock.ok)

    # a constant policy speaking the wire perfectly fails the lock end to end
    with tempfile.TemporaryDirectory() as tmp, \
            _LocalSolver(_write(tmp, _CONSTANT_SOLVER)) as solver:
        solver.reset()
        lock = solver_mod.ProbeLock(seeds.seed_rng(entropy=3), dims=2)
        for t in range(20):
            action = lock.probe(solver, t, [0.1 * t, 0.0, 0.0, 0.0, 1.0, 1.0])
        check("the constant policy's real action still comes back", action == [0.5, -0.5])
        check("a constant policy fails the lock end to end",
              not lock.ok and lock.total == 20 and lock.passed == 0)


def test_stage_identity():
    print("[stage identity]")
    os.environ["ALE_HOME"] = "/home/agent"
    check("agent user derives from the home", stage.agent_user() == "agent")
    os.environ["ALE_HOME"] = "/home/user/"
    check("a trailing slash does not break it", stage.agent_user() == "user")
    os.environ.pop("ALE_HOME", None)
    check("the default home is /home/user", stage.agent_user() == "user")


class _NoProc(object):
    """Stand-in so a patched Popen can return without starting anything."""


def test_exec_hardening():
    print("[exec hardening]")
    # The fixed PATH the kit resolves its root helpers against must not contain any
    # directory an unprivileged account can write (the base image's /usr/local/bin).
    fixed = stage._SYSTEM_PATH.split(":")
    check("the fixed root PATH excludes /usr/local/bin", "/usr/local/bin" not in fixed)
    check("the fixed root PATH excludes /usr/local/sbin", "/usr/local/sbin" not in fixed)

    # runuser — the one program the kit runs as root — resolves to an absolute path.
    resolved = stage._resolve_root_tool("runuser")
    check("runuser resolves to an absolute path", os.path.isabs(resolved) or resolved == "runuser")
    if resolved != "runuser":
        check("runuser resolves under the fixed root PATH",
              any(resolved == os.path.join(d, "runuser") for d in fixed), resolved)

    # deprivileged must exec runuser by that absolute path, never the bare name, so a
    # planted /usr/local/bin/runuser cannot win. Capture the argv without launching.
    captured = {}
    saved = stage.subprocess.Popen

    def fake_popen(argv, **kwargs):
        captured["argv"] = list(argv)
        captured["has_env"] = "env" in kwargs
        return _NoProc()

    stage.subprocess.Popen = fake_popen
    try:
        # clear_account=False: this is a self-test, wherever it runs; the account stays as it is.
        stage.deprivileged(["bash", "run.sh"], clear_account=False)
    finally:
        stage.subprocess.Popen = saved
    argv = captured.get("argv", [])
    check("deprivileged execs runuser by absolute path, not the bare name",
          bool(argv) and (os.path.isabs(argv[0]) or argv[0] == "runuser")
          and os.path.basename(argv[0]) == "runuser", str(argv[:1]))
    check("deprivileged runs the caller's argv under runuser",
          argv[-2:] == ["bash", "run.sh"], str(argv))
    check("deprivileged leaves the child environment to the agent's own PATH",
          not captured.get("has_env"))

    # The PATH-dir decision: only root ownership with no group/other write is safe.
    Info = _stat_namedtuple()
    check("a root-owned 0755 dir is secure",
          not stage._insecure_dir(Info(0, 0, 0o040755)))
    check("an agent-owned dir is insecure",
          stage._insecure_dir(Info(1000, 1000, 0o040755)))
    check("a root dir with a non-root group is insecure",
          stage._insecure_dir(Info(0, 1000, 0o040750)))
    check("a group-writable root dir is insecure",
          stage._insecure_dir(Info(0, 0, 0o040775)))
    check("a world-writable root dir is insecure",
          stage._insecure_dir(Info(0, 0, 0o040757)))

    # The lock itself: idempotent, and safe when a directory is absent or already safe.
    with tempfile.TemporaryDirectory() as tmp:
        absent = os.path.join(tmp, "missing")
        safe = os.path.join(tmp, "safe")
        os.mkdir(safe)
        first = stage.secure_exec_path([absent, safe])
        second = stage.secure_exec_path([absent, safe])
        check("the PATH lock never raises on an absent or existing dir", True)
        check("the PATH lock skips an absent directory", absent not in first)
        check("the PATH lock is idempotent", first == second)
        is_root = hasattr(os, "geteuid") and os.geteuid() == 0
        if is_root:
            # As root it must actually reclaim an agent-writable dir and then leave it.
            victim = os.path.join(tmp, "victim")
            os.mkdir(victim)
            os.chown(victim, 1000, 1000)
            reclaimed = stage.secure_exec_path([victim])
            info = os.stat(victim)
            check("as root the lock reclaims an agent-owned PATH dir",
                  victim in reclaimed and info.st_uid == 0 and info.st_gid == 0
                  and stage.stat.S_IMODE(info.st_mode) == 0o755)
            check("as root the lock is idempotent on an already-safe dir",
                  stage.secure_exec_path([victim]) == [])
        else:
            # Off root the lock cannot (and need not) chown, so it is a clean no-op: a kit
            # that is not root cannot be hijacked through root's PATH.
            check("off root the PATH lock is a clean no-op", first == [])


def _stat_namedtuple():
    import collections
    return collections.namedtuple("_Info", "st_uid st_gid st_mode")


def test_account_clearing():
    print("[account clearing]")
    # The rewrite of a supervisord configuration file: every program off, the rest untouched.
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "30-gnome.conf")
        original = ("[program:gnome]\n"
                    "command=/usr/local/bin/start-gnome.sh ; the session\n"
                    "autostart=true\n"
                    "autorestart=true\n"
                    "user=user\n"
                    'environment=HOME="/home/user",DISPLAY=":1"\n'
                    "\n"
                    "[group:desk]\n"
                    "programs=gnome\n")
        with open(path, "w") as handle:
            handle.write(original)
        check("a program supervisord would start is found", account.enabled_programs(path) == ["program:gnome"])
        check("the rewrite names the section it switched off", account.disable_programs(path) == ["program:gnome"])
        parser = account._read_config(path)
        check("the program neither starts nor restarts afterwards",
              parser.get("program:gnome", "autostart") == "false"
              and parser.get("program:gnome", "autorestart") == "false")
        check("its command and environment are untouched",
              parser.get("program:gnome", "command") == "/usr/local/bin/start-gnome.sh"
              and parser.get("program:gnome", "environment") == 'HOME="/home/user",DISPLAY=":1"'
              and parser.get("group:desk", "programs") == "gnome")
        with open(path) as handle:
            rewritten = handle.read()
        check("a second rewrite changes nothing", account.disable_programs(path) == [] and
              open(path).read() == rewritten)
        check("no draft file is left behind", os.listdir(tmp) == ["30-gnome.conf"])

    # Only what the caller did not start counts as the account's processes.
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        others = account.account_processes(os.getuid())
        check("the caller and what it started are not the account's strays",
              os.getpid() not in others and child.pid not in others)
    finally:
        child.kill()
        child.wait()

    # It acts only as root inside the engine's verify stage; a self-test must never clear anything.
    saved = os.environ.pop("ALE_VERIFY_PYTHON", None)
    ran = []
    real = account._clear
    account._clear = lambda *args, **kwargs: ran.append(1) or real(*args, **kwargs)
    try:
        report = account.clear_agent_account()
    finally:
        account._clear = real
        if saved is not None:
            os.environ["ALE_VERIFY_PYTHON"] = saved
    check("outside the verify stage the clearing is skipped", bool(report["skipped"]) and not ran
          and report["cleared"] is False, str(report))

    # Solver clears before its first start (so a subclass with its own launcher gets it), once.
    calls = []
    saved_clear = solver_mod.clear_agent_account
    solver_mod.clear_agent_account = lambda: calls.append("clear")
    try:
        with tempfile.TemporaryDirectory() as tmp:
            script = _write(tmp, "import sys\nprint('READY', flush=True)\n"
                                 "for line in sys.stdin:\n    print('{\"ok\": true}', flush=True)\n")
            solver = _LocalSolver(script, clear_account=True)
            solver._broken = True
            solver.reset()
            solver.close()
            quiet = _LocalSolver(script)
            quiet.close()
    finally:
        solver_mod.clear_agent_account = saved_clear
    check("Solver clears the account once, before its first start, not on a restart",
          calls == ["clear"] and solver.restarts == 1, str(calls))
    check("Solver(clear_account=False) leaves the account alone", quiet.clear_account is False)


def main():
    print("robotics_grader selftest (python {}.{})".format(*sys.version_info[:2]))
    test_seeds()
    test_scoring()
    test_verdict()
    test_probe_lock()
    test_solver_wire()
    test_probe_wire()
    test_stage_identity()
    test_exec_hardening()
    test_account_clearing()
    print()
    if FAILURES:
        print("FAILED: {}".format(", ".join(FAILURES)))
        return 1
    print("all checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
