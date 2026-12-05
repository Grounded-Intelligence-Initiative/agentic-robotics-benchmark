"""Audit a frozen ordinary artifact under the task's real IsolatedSolver."""
import argparse
import hashlib
import json
from pathlib import Path
import time

from arena_episode import run_episode
from workcell import ArenaRound
from isolated_solver import IsolatedSolver
from robotics_grader import ProbeLock, seed_rng

class TimedSolver(IsolatedSolver):
    def act(self, t, observation):
        started = time.monotonic()
        action = super().act(t, observation)
        self.measurements.append({"t": t, "seconds": time.monotonic() - started,
                                  "action_sha256": hashlib.sha256(json.dumps(action, sort_keys=True).encode()).hexdigest()})
        return action

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument("--submission", default="/home/user/submission")
    args = parser.parse_args()
    folder = Path(args.output)
    folder.mkdir(parents=True, exist_ok=True)
    lock = ProbeLock(seed_rng(), pass_fraction=0.5)
    with TimedSolver(submission=args.submission, step_timeout=15) as solver:
        solver.measurements = []
        worlds = [ArenaRound(17), ArenaRound(23)]
        try:
            observations = [world.observation() for world in worlds]
        finally:
            for world in worlds:
                world.close()
        solver.reset()
        first = solver.act(0, observations[0])
        solver.act(0, observations[1])
        repeated = solver.act(0, observations[0])
        assert first == repeated, "Repeated initial query advanced or contaminated state"
        solver.reset()
        assert solver.act(0, observations[0]) == first, "Reset did not reproduce the initial response"
        solver.reset()
        result = run_episode(17, 23, solver, lock, record_path=folder / "round", max_actions=20)
        timing = solver.measurements
    summary = {"scope": "Training-layout end-to-end audit, standard20-action cap and15s deadline; not the official8-layout score", "privileged_reference": 0,
               "completed": result["left"] + result["right"], "actions": result["actions"],
               "terminal_reward": {x["id"]: x["scored"] for x in result["items"]},
               "probe": lock.rewards(), "reply_timing": timing,
               "maximum_reply_seconds": max(x["seconds"] for x in timing)}
    (folder / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary), flush=True)
    assert summary["completed"] > 0, "No end-to-end completion on the development layout"
    assert summary["probe"]["match_lock_ok"], "Real initial-observation responsiveness pair failed"

if __name__ == "__main__":
    main()
