"""Regression test (maintainers' review): a reply that runs the controller's time budget out is not applied, even an
episode's terminal reply (sat_grade.run_episodes checks the budget after charging each reply and its frames).

    python3 review/test_budget.py          # from tests/; prints ok, exit status 0

A stub controller answers instantly with "done" on its first reply and asks for one frame; the clock is placed just
below the cap before that reply, so that the frame's charge crosses it. Expected: the episode aborts (credit 0, not
scored, reason "budget"). With the clock far below the cap the same episode is scored."""

import json
import os
import sys

TESTS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, TESTS)

import episode as EP  # noqa: E402
import sat_grade as G  # noqa: E402


class StubSolver(object):
    def reset(self):
        return True

    def act(self, t, obs):
        return dict(EP.hold_action(obs["arm"]["q"]), cams=1, done=True)


def run(clock_s):
    sites = json.load(open(os.path.join(TESTS, "clients.json")))["units"]
    ep = json.load(open(os.path.join(TESTS, "hidden", "episodes.json")))["episodes"][0]
    clock = G.Clock()
    clock.s = clock_s
    cfg = dict(G.CONFIG, grader_budget_s=9000.0, image_cost_s=0.1, probe_rate=0.0)
    records, _lock = G.run_episodes(StubSolver(), [(0, ep["unit"], int(ep["seed"]))], sites, False, config=cfg,
                                    clock=clock)
    return records[0], clock.s


def main():
    rec, s = run(9000.0 - 0.01)
    assert not rec["scored"] and rec["credit"] == 0.0 and "budget" in rec["reason"], rec
    assert rec["steps"] == 0, rec                       # the over-budget reply was not applied
    rec2, _ = run(0.0)
    assert rec2["scored"] and rec2["steps"] == 1, rec2  # the same reply within the budget is applied and scored
    print("ok: over-budget terminal reply aborted at %.2f s (not applied); within budget scored after 1 step" % s)


if __name__ == "__main__":
    main()
