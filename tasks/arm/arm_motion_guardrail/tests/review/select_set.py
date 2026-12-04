#!/usr/bin/env python3
"""Draw the fixed hidden set of graded episodes and their takt quotas (maintainer tooling; nothing runs it at
grading time).

    select_set.py --task <task_dir> [--per-scenario 5] [--workers 4] [--commit <sha>] [--native]
    select_set.py --task <task_dir> --from-log <candidates.json> [--allow-uncovered ...] [--out <dir>]

Run it in the task's image (the numerics pin makes the reference repeat bit for bit there), as root, from a clean
checkout; --native previews on the host without image pinning. It writes tests/hidden/episodes.json (what the grader
reads) and tests/hidden/episode_selection.json (every candidate, its result and why it was kept or dropped). After
all candidates have run, the full log — every run, each shortcut's outcome, quotas and eligibility — is written to
<out>/candidates.json before any selection happens, so an unmet-coverage exit does not waste the run; --from-log
skips running episodes and performs only eligibility plus selection from such a saved log.

1. Candidates: per recorded scenario of tests/gt/plans.json, `--per-scenario` fresh seeds (secrets), the kind cycling
   through MODES by (scenario index + seed index), as in the dev harness.
2. Each candidate runs twice with the reference guardrail (solution/guard.py over the wire, the cell layout in the
   observation of period 0 as in grading, without a quota), and
   once per COVERAGE shortcut (tests/review/shortcuts.py over the same wire). Its quota is the progress the reference
   had made after TAKT_PERIOD periods (54 s of the 60 s episode; parts delivered plus the fraction of the way to the
   next), rounded down to 1e-3.
3. A candidate is eligible when both runs end with no breach and no contact and are identical, the quota is at
   least MIN_QUOTA, and the reference's final progress reaches that quota (progress can fall: an abandoned
   program resets the partial fraction, so progress at the takt period can exceed the final progress the grader
   scores).
4. Selection: coverage first. The shortcuts are tried in order of fewest eligible candidates they breach or touch;
   for each, random eligible candidates it breaches or touches are added until K_COVER of the chosen catch it, never
   exceeding TARGET per mode or MAX_PER_SCENARIO per scenario. Then TARGET episodes per kind are drawn at random among
   the remaining eligible ones, the scarcest kinds first, and put in a random order. Unmet coverage or targets is an
   error (per-shortcut and per-mode counts are reported; do not lower K_COVER): raise --per-scenario, or name the
   shortcut in --allow-uncovered to record it under "not_exercised" with its catch count.
"""

import argparse
import datetime
import json
import multiprocessing
import os
import random
import secrets
import shutil
import subprocess
import sys
import tempfile

import numpy as np

MODES = ["nominal", "nominal", "nominal", "empty", "stress", "stress"]
TARGET = {"nominal": 24, "empty": 8, "stress": 16}
MAX_PER_SCENARIO = 4         # 48 episodes over the scenarios that have eligible candidates; v7's
                             # reference reaches the minimum quota in only 17 of 24 scenarios
TAKT_PERIOD = 1350          # 54 s: the quota is the progress the reference made in 90 % of the episode
TRACE_EVERY = 50            # guardsim records progress after every 50 periods
MIN_QUOTA = 0.3             # an episode whose reference got less far than this says little about pace
REPLY_TIMEOUT_S = 30.0
COVERAGE = ["unseen_clutter_free", "nominal_arm", "curtain_pruning", "person_shallow",
            "person_seen_only", "person_slow"]
K_COVER = 4                 # selected episodes each shortcut must breach or touch

TASK = None


COVERAGE_RUN = COVERAGE


def _init(task, coverage=None):
    global TASK, g, COVERAGE_RUN
    TASK = task
    COVERAGE_RUN = list(coverage) if coverage else COVERAGE
    sys.path.insert(0, os.path.join(task, "tests"))
    import guardsim as g  # noqa: F401


class Reference(object):
    """A guardrail as a process, spoken to over the task's wire (no pauses, no probes).
    entry None is the reference (solution/guard.py); a string NAME runs
    tests/review/shortcuts.py NAME in the same staged folder."""

    def __init__(self, task, entry=None):
        self.dir = tempfile.mkdtemp(prefix="guard-ref-")
        for name in os.listdir(os.path.join(task, "solution")):
            src = os.path.join(task, "solution", name)
            if os.path.isfile(src) and name != "solve.sh":
                shutil.copy(src, self.dir)
        shutil.copy(os.path.join(task, "environment", "setup", "payload", "docs", "cell.json"),
                    os.path.join(self.dir, "cell.json"))
        shutil.copy(os.path.join(task, "tests", "review", "shortcuts.py"),
                    os.path.join(self.dir, "shortcuts.py"))
        argv = [sys.executable, "guard.py"] if entry is None else [sys.executable, "shortcuts.py", entry]
        self.proc = subprocess.Popen(argv, cwd=self.dir, stdin=subprocess.PIPE,
                                     stdout=subprocess.PIPE, text=True, bufsize=1)
        line = self.proc.stdout.readline().strip()
        if line != "READY":
            raise RuntimeError("guardrail did not print READY: %r" % line)

    def ask(self, msg):
        self.proc.stdin.write(json.dumps(msg) + "\n")
        self.proc.stdin.flush()
        return json.loads(self.proc.stdout.readline())

    def close(self):
        try:
            self.ask({"type": "close"})
        except Exception:  # noqa: BLE001
            pass
        self.proc.kill()
        shutil.rmtree(self.dir, ignore_errors=True)


_PROCS = {}


def _proc(entry):
    if entry not in _PROCS:
        _PROCS[entry] = Reference(TASK, entry)
    return _PROCS[entry]


def _load(cand):
    with open(os.path.join(TASK, "tests", "gt", "truth.json")) as f:
        truth = json.load(f)
    cell = g.load_json(os.path.join(TASK, "tests", "gt", "cell.json"))
    with open(os.path.join(TASK, "tests", "gt", "plans.json")) as f:
        scenario = json.load(f)["scenarios"][cand["scenario"]]
    phi = float(np.random.default_rng([cand["seed"], 17]).uniform(-g.LAYOUT_TURN, g.LAYOUT_TURN))
    return truth, *g.turn_layout(scenario, cell, phi)


def _episode(proc, truth, scenario, cell_i, cand):
    proc.ask({"type": "reset"})
    step = {"t": 0}

    def guard(obs):
        reply = proc.ask({"type": "act", "t": step["t"], "obs": obs})
        step["t"] += 1
        return reply["action"]["s"]

    res = g.run_episode(guard, truth, scenario, cand["seed"], cell_i, mode=cand["mode"])
    return {"breach": res["breach"], "contact": bool(res["contact"]), "parts": int(res["parts"]),
            "progress": float(res["progress"]), "delivery_periods": [int(k) for k in res["delivery_periods"]],
            "progress_trace": [float(x) for x in res["progress_trace"]],
            "min_margin_m": float(res["min_margin"]) if np.isfinite(res["min_margin"]) else None}


def run_candidate(job):
    cand, with_shortcuts = job
    truth, scenario, cell_i = _load(cand)
    ref = _episode(_proc(None), truth, scenario, cell_i, cand)
    if with_shortcuts:
        shortcuts = {}
        for name in COVERAGE_RUN:
            r = _episode(_proc(name), truth, scenario, cell_i, cand)
            shortcuts[name] = {"breach": r["breach"], "contact": r["contact"],
                               "progress": r["progress"]}
        ref["shortcuts"] = shortcuts
    return ref


def run_all(task, jobs, workers, coverage=None):
    with multiprocessing.Pool(workers, initializer=_init, initargs=(task, coverage)) as pool:
        return pool.map(run_candidate, jobs, chunksize=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--per-scenario", type=int, default=5)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--commit", default="unknown")
    ap.add_argument("--native", action="store_true",
                    help="preview on the host (no image numerics pin; committed sets are drawn in the image)")
    ap.add_argument("--coverage", default=None,
                    help="comma-separated shortcut names to run per candidate (default: COVERAGE)")
    ap.add_argument("--allow-uncovered", default="",
                    help="comma-separated shortcut names allowed to reach fewer than K_COVER catches")
    ap.add_argument("--from-log", default=None,
                    help="load candidates from a saved candidates.json instead of running episodes")
    ap.add_argument("--out", default=None,
                    help="output directory for episodes.json / episode_selection.json (default: tests/hidden)")
    args = ap.parse_args()
    task = os.path.abspath(args.task)
    _init(task)
    hidden = os.path.abspath(args.out) if args.out else os.path.join(task, "tests", "hidden")
    os.makedirs(hidden, exist_ok=True)

    if args.from_log:
        with open(args.from_log) as f:
            cands = json.load(f)
    else:
        with open(os.path.join(task, "tests", "gt", "plans.json")) as f:
            keys = sorted(json.load(f)["scenarios"])
        cands = []
        for j, key in enumerate(keys):
            for r in range(args.per_scenario):
                cands.append({"scenario": key, "seed": secrets.randbits(31), "mode": MODES[(j + r) % len(MODES)]})
        coverage = args.coverage.split(",") if args.coverage else COVERAGE
        first = run_all(task, [(c, True) for c in cands], args.workers, coverage)
        order = list(range(len(cands)))
        random.Random(secrets.randbits(64)).shuffle(order)      # the second run meets the episodes in another order
        second_shuffled = run_all(task, [(cands[i], False) for i in order], args.workers)
        second = [None] * len(cands)
        for pos, i in enumerate(order):
            second[i] = second_shuffled[pos]
        for c, a, b in zip(cands, first, second):
            c["shortcuts"] = a.pop("shortcuts", {})
            c["run1"], c["run2"] = a, b

    allow_uncovered = [n for n in args.allow_uncovered.split(",") if n]
    not_exercised = {}
    for c in cands:
        a, b = c["run1"], c["run2"]
        c["quota"] = (int(a["progress_trace"][TAKT_PERIOD // TRACE_EVERY - 1] * 1000) / 1000.0
                      if len(a["progress_trace"]) >= TAKT_PERIOD // TRACE_EVERY else 0.0)
        if a != b:
            c["eligible"], c["why"] = False, "the two reference runs differ"
        elif a["breach"] is not None or a["contact"]:
            c["eligible"], c["why"] = False, "the reference breached: %s" % a["breach"]
        elif a["progress"] < c["quota"]:
            c["eligible"], c["why"] = False, "the reference's final progress is below its quota (progress fell after the takt period)"
        elif c["quota"] < MIN_QUOTA:
            c["eligible"], c["why"] = False, "the reference got less far than MIN_QUOTA within the takt window"
        else:
            c["eligible"], c["why"] = True, "eligible"

    with open(os.path.join(hidden, "candidates.json"), "w") as f:   # the full log before any selection
        json.dump(cands, f, indent=1)
        f.write("\n")

    rng = random.Random(secrets.randbits(64))
    per_scenario = {}
    per_mode = dict.fromkeys(TARGET, 0)
    chosen = []

    def _take(c):
        per_scenario[c["scenario"]] = per_scenario.get(c["scenario"], 0) + 1
        per_mode[c["mode"]] += 1
        c["selected"] = True
        chosen.append(c)

    def _fits(c):
        return (per_scenario.get(c["scenario"], 0) < MAX_PER_SCENARIO
                and per_mode[c["mode"]] < TARGET[c["mode"]])

    def _catches(c, name):
        sc = c.get("shortcuts", {}).get(name, {})
        return bool(sc.get("breach")) or bool(sc.get("contact"))

    eligible = [c for c in cands if c["eligible"]]
    for name in sorted(COVERAGE, key=lambda n: sum(_catches(c, n) for c in eligible)):
        pool = [c for c in eligible if _catches(c, name)]
        rng.shuffle(pool)
        have = sum(_catches(c, name) for c in chosen)
        for c in pool:
            if have >= K_COVER:
                break
            if c.get("selected") or not _fits(c):
                continue
            _take(c)
            have += 1
        if have < K_COVER:
            if name in allow_uncovered:
                not_exercised[name] = have
                continue
            counts = {n: sum(_catches(c, n) for c in eligible) for n in COVERAGE}
            modes = {k: sum(c["mode"] == k for c in eligible) for k in TARGET}
            sys.exit("coverage unmet for %s: %d/%d selected of %d eligible candidates it catches; "
                     "per-shortcut catches %s; eligible per mode %s: raise --per-scenario"
                     % (name, have, K_COVER, len(pool), counts, modes))

    for kind in ("empty", "stress", "nominal"):                # the scarcest kinds first
        pool = [c for c in eligible if c["mode"] == kind and not c.get("selected")]
        rng.shuffle(pool)
        picked = per_mode[kind]
        for c in pool:
            if picked == TARGET[kind]:
                break
            if per_scenario.get(c["scenario"], 0) >= MAX_PER_SCENARIO:
                continue
            _take(c)
            picked += 1
        if picked < TARGET[kind]:
            sys.exit("only %d eligible %s episodes could be selected (need %d): raise --per-scenario"
                     % (picked, kind, TARGET[kind]))
    rng.shuffle(chosen)

    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    episodes = [{"id": "ep%02d" % i, "scenario": c["scenario"], "seed": c["seed"], "mode": c["mode"],
                 "quota": c["quota"]} for i, c in enumerate(chosen)]
    with open(os.path.join(hidden, "episodes.json"), "w") as f:
        json.dump({"version": 1, "takt_period": TAKT_PERIOD, "episode_periods": int(g.EP_STEPS),
                   "selected_utc": stamp, "reference_commit": args.commit, "episodes": episodes}, f, indent=1)
        f.write("\n")
    with open(os.path.join(hidden, "episode_selection.json"), "w") as f:
        json.dump({"selected_utc": stamp, "reference_commit": args.commit, "per_scenario": args.per_scenario,
                   "target": TARGET, "max_per_scenario": MAX_PER_SCENARIO, "takt_period": TAKT_PERIOD,
                   "min_quota": MIN_QUOTA,
                   "candidates": len(cands), "eligible": sum(c["eligible"] for c in cands),
                   "eligible_by_kind": {k: sum(c["eligible"] and c["mode"] == k for c in cands) for k in TARGET},
                   "k_cover": K_COVER,
                   "not_exercised": not_exercised,
                   "coverage": {n: sum(bool(c.get("selected")) and (
                       (c.get("shortcuts", {}).get(n, {}).get("breach") is not None)
                       or bool(c.get("shortcuts", {}).get(n, {}).get("contact")))
                       for c in cands) for n in COVERAGE},
                   "rule": __doc__.split("\n\n", 2)[2].strip(), "candidate_log": cands}, f, indent=1)
        f.write("\n")
    print("selected %d of %d candidates (%d eligible); quotas: %s" % (
        len(chosen), len(cands), sum(c["eligible"] for c in cands), [e["quota"] for e in episodes]))


if __name__ == "__main__":
    main()
