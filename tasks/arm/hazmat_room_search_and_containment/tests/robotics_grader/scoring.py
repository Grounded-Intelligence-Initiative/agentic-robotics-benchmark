"""Turning what a task measures into the reward.

A task's score is what the task itself measures: one number in [0, 1], where 0 is the worst
outcome and 1 a perfect result. The reward is that number, as it is:

    reward = clamp(measured, 0, 1)

Nothing divides it. In particular it is not divided by what the task's reference solution
measures: a submission that does half of what the task asks scores 0.5 whether the reference
solution reaches 0.6 or 1.0, and two submissions that both do better than the reference
still differ in their rewards.

That puts one obligation on the task: **its metric has to be its score.** A cost (a mean
distance, an error in metres), a count, a gain in percentage points, or any quantity where
lower is better is not a score as it is. The task redefines it, in its own grader, as a
quantity in [0, 1] where 1 is a perfect result — a success rate, the fraction of the work
done, one minus an error over the error of doing nothing — and reports that. The kit does
not guess a scale: a measured value outside [0, 1] is a task error, not a clamp, because a
clamp would hide a metric that is on the wrong scale for the life of the task. (A value
within 1e-6 of either end is rounding, and is clamped.)

The reference solution still matters, for review. `tests/anchor.json` is the task's record
of it: `value` is what the reference solution measured, on the same metric, in a real run
when the task was reviewed — never a figure printed elsewhere — and `full_at` is the
fraction of that value a later re-validation must still reach, the tolerance for another
machine or fresh seeds. The benchmark's gate reads the record: it accepts a task whose
untouched sandbox scores 0 and whose reference solution reaches `value * full_at`. No score
is computed from it, which is why `ratio_rewards` below takes the reference's value and does
nothing with it but say whether it is recorded.

The record never appears on an agent-readable path. It lives in the verify stage folder,
which is absent from the sandbox while the agent works. The agent is told what is measured,
not what the reference solution measured.
"""

import json
import math
import os
import sys

from .stage import fail, stage_dir

__all__ = ["measured_rewards", "ratio", "ratio_rewards", "read_anchor", "stage_config",
           "zero_verdict"]

#: The default bound of `ratio()`. No score uses it.
DEFAULT_CAP = 1.5
#: How far outside [0, 1] a measured value may lie and still be rounding (it is clamped).
SCORE_TOLERANCE = 1e-6


def stage_config(name="grader_config.json", default=None):
    """Grader knobs, read from the stage folder (`tests/grader_config.json`).

    Deliberately not in task.toml: its `[metadata]` has no runtime behavior, and episode
    counts, probe rates and deadlines are the grader's business anyway.

    NOT `config.json` — the engine writes its own verification config (Judge settings)
    to `tests/config.json` at verify time (`ALE_VERIFY_CONFIG_PATH`), silently replacing
    any file the task shipped under that name. `instruction.md`, `trajectory.json`,
    `llm-judge.jsonl` and `agent-judge.jsonl` are reserved the same way.
    """
    path = os.path.join(stage_dir(), name)
    try:
        with open(path) as handle:
            return json.load(handle)
    except (IOError, OSError, ValueError):
        return {} if default is None else default


def read_anchor(name="anchor.json"):
    """The task's record of its reference solution (`tests/anchor.json`): `(value, payload)`.

    `value` is what the reference solution measured when the task was reviewed, and `payload`
    the whole file (`metric`, `full_at`, `source`, and whatever else the task keeps there).
    No score is computed from either. A grader reads the record to say in its verdict
    whether the reference's value has been recorded (`anchor_recorded`).

    Returns `(None, payload)` while `value` is still null. That is the authoring state of a
    task: nobody knows what the reference solution measures before a real run, so the grader
    scores that run like any other and reports the measured value, and the benchmark's gate
    answers `needs_anchor` with the number to write into the file.

    A missing or unreadable file is a task error: that is a broken task, not an unfinished
    one.
    """
    path = os.path.join(stage_dir(), name)
    try:
        with open(path) as handle:
            payload = json.load(handle)
    except (IOError, OSError, ValueError) as exc:
        fail("cannot read the anchor at {}: {}".format(path, exc))
    value = payload.get("value")
    return (None if value is None else float(value)), payload


def ratio(measured, anchor, cap=DEFAULT_CAP, higher_is_better=True):
    """The bounded ratio of a measured value to a reference value: a comparison, not a score.

    No reward is computed from it (see the module docstring). It stays for a task that wants
    the comparison for a purpose of its own, such as a line in its log.

    Requires quantities on a POSITIVE scale, where 0 is the worst possible outcome: with a
    negative reference the division inverts the ordering, so a better result would compare
    *lower*. See `_check_scale`.
    """
    measured = float(measured)
    anchor = float(anchor)
    _check_scale(measured, anchor)
    if higher_is_better:
        # inf would silently give the cap; on a higher-is-better quantity it can only be
        # a grader defect, so it is a task error rather than a jackpot.
        if not math.isfinite(measured):
            fail("measured is {} — a higher-is-better quantity must be finite".format(measured))
        raw = measured / anchor if anchor else 0.0
    else:
        # Lower-is-better inverts: a measured 0 would be a perfect ratio, which for error
        # quantities means "the rollout never happened" far more often than "flawless".
        # inf is the legitimate worst case ("no usable episode") and gives 0.
        raw = (anchor / measured) if measured > 0 else 0.0
    return max(0.0, min(raw, float(cap)))


def _check_scale(measured, anchor):
    """Refuse a ratio whose sign breaks the comparison.

    A task error, not a zero: with a reference at or below zero every ratio would be ordered
    backwards, and a negative measured value against a positive reference is not on the
    scale the reference is on.
    """
    if anchor <= 0.0:
        fail(
            "anchor is {} — the ratio needs quantities on a positive scale where 0 is the "
            "worst outcome. A negative or zero reference inverts the ordering, so a better "
            "result would compare lower.".format(anchor)
        )
    if measured < 0.0:
        fail(
            "measured {} is negative against a positive anchor {} — the two are not on one "
            "scale where 0 is the worst outcome.".format(measured, anchor)
        )


def _refuse_ratio_name(names, where):
    """`ratio` is not a name a task's metric or extra may take.

    The earlier kit wrote the ratio to the reference solution under that name, and the tools
    that read verdicts take a metric named `ratio` as the mark of a verdict that is relative
    to the reference. A task's own quantity of that name would be read as that mark.
    """
    if "ratio" in names:
        fail("{} is named `ratio` — that name marks a verdict that is relative to the "
             "reference solution (the earlier kit wrote it), and the tools that read "
             "verdicts go by it. Give the task's own quantity another name.".format(where))


def measured_rewards(measured, metric_name="measured", locks_ok=True, extra=None,
                     anchor_recorded=True):
    """Build the verdict envelope — `{"rewards": ..., "metrics": ...}` — from the task's
    measurement: `reward = clamp(measured, 0, 1)`.

    `measured` is the task's metric for this run, and it must be the task's score: a finite
    number in [0, 1] where 1 is a perfect result. Anything else is a TASK ERROR (`fail`),
    not a zero and not a clamp: a gain in points, a cost, a count or a value that is not a
    number says that the task's metric is not a score, and the task has to redefine it. Only
    a value within 1e-6 of 0 or 1 is taken as rounding and clamped.

    `rewards` carries only `reward`, the one value the engine reads (rounded half-up to two
    decimals). `metrics` carries what is worth keeping beside it and nothing gates: the
    measured value under `metric_name` (the name `tests/anchor.json` declares as `metric`),
    `anchor_recorded` (1.0 or 0.0: whether the task's record of its reference solution holds
    a value; the benchmark's gate reads it), and `extra` (lock outcomes, abort counts, the
    parts a score is made of). A metric or an extra named `ratio` is refused, see
    `_refuse_ratio_name`.

    `locks_ok=False` zeroes the reward outright. A failed match lock does not mean "scored
    a little lower"; it means the number was not produced by solving the task, so there is
    nothing to report as a score. The measured value stays in `metrics`, for the record.
    """
    try:
        value = float(measured)
    except (TypeError, ValueError):
        fail("{} is {!r}, not a number — a task's metric must be its score: a quantity in "
             "[0, 1] where 1 is a perfect result.".format(metric_name, measured))
    if not math.isfinite(value):
        fail("{} is {} — a task's metric must be its score: a finite quantity in [0, 1] "
             "where 1 is a perfect result. A run with nothing to measure scores 0 "
             "(`zero_verdict`), it does not measure infinity.".format(metric_name, value))
    if not -SCORE_TOLERANCE <= value <= 1.0 + SCORE_TOLERANCE:
        fail("{} is {} — a task's metric must be its score: a quantity in [0, 1] where 1 is "
             "a perfect result. The kit does not rescale or clamp a metric on another scale "
             "(a cost, a count, a gain in points, a lower-is-better error): redefine it in "
             "the task's grader as such a score, and record what the reference solution "
             "measures on it in tests/anchor.json.".format(metric_name, value))
    _refuse_ratio_name((metric_name,), "the metric")
    metrics = {
        "anchor_recorded": 1.0 if anchor_recorded else 0.0,
        metric_name: value,                 # as measured, before the clamp
    }
    if extra:
        _refuse_ratio_name(extra, "an extra metric")
        metrics.update({k: float(v) for k, v in extra.items()})
    reward = max(0.0, min(value, 1.0)) if locks_ok else 0.0
    return {"rewards": {"reward": reward}, "metrics": metrics}


def ratio_rewards(measured, anchor, cap=DEFAULT_CAP, higher_is_better=True,
                  metric_name="measured", locks_ok=True, extra=None, full_at=1.0):
    """`measured_rewards`, under the name and the signature graders already call.

    The earlier kit divided the measured value by the reference solution's (`anchor`),
    capped that ratio at `cap` and let the reward reach 1.0 at `full_at`. The reward is now
    the measured value itself, exactly as `measured_rewards` gives it. `anchor`, `cap` and
    `full_at` are still accepted, so a grader written against the earlier kit runs as it
    is, and no score depends on them: of the three only `anchor` is looked at, for whether
    it is None. A new grader calls `measured_rewards`.

    `anchor=None` (the reference solution's value is not recorded yet, see `read_anchor`) is
    scored like any other run. The verdict says `anchor_recorded` 0.0, and a note on stderr
    asks for the value to be recorded in `tests/anchor.json`.

    `higher_is_better=False` is a task error: a lower-is-better quantity is not a score.
    """
    if not higher_is_better:
        fail("higher_is_better is False for {} — a lower-is-better quantity is not a score. "
             "A task's metric must be its score, a quantity in [0, 1] where 1 is a perfect "
             "result: redefine the cost in the task's grader (one minus the error over the "
             "error of doing nothing, the fraction of episodes inside a tolerance) and "
             "report that.".format(metric_name))
    verdict = measured_rewards(measured, metric_name=metric_name, locks_ok=locks_ok,
                               extra=extra, anchor_recorded=anchor is not None)
    if anchor is None:
        print("[grader] tests/anchor.json holds no `value` yet — this run MEASURED {} = {}. "
              "When this is the reference solution's run, record the number there as `value`: "
              "it is the task's review record of its reference solution, and no score is "
              "computed from it.".format(metric_name, measured), file=sys.stderr, flush=True)
    return verdict


def zero_verdict(reason=None, anchored=False, extra=None):
    """The honest zero: the verdict an absent or unusable submission earns.

    An untouched sandbox must produce a real verdict of reward 0.0 — a crash would read as a
    broken task, not as an agent that did nothing — and both `ale validate` and the
    benchmark's gate ask for exactly that. The reward key matches `measured_rewards`'
    exactly, and the reason rides along as the verdict's `diagnostic`, which `write_verdict`
    records in `verification.json`.

    Deliberately reports NO measured value: nothing was measured, and a 0.0 under the
    metric's name would read as a measurement. `anchored` states the truth about the task's
    record of its reference solution (whether `tests/anchor.json` holds a value), which
    exists independently of whether a submission does.
    """
    if reason:
        print("[grader] scoring 0: {}".format(reason), file=sys.stderr, flush=True)
    metrics = {"anchor_recorded": 1.0 if anchored else 0.0}
    if extra:
        _refuse_ratio_name(extra, "an extra metric")
        metrics.update({k: float(v) for k, v in extra.items()})
    verdict = {"rewards": {"reward": 0.0}, "metrics": metrics}
    if reason:
        verdict["diagnostic"] = "scoring 0: {}".format(reason)
    return verdict
