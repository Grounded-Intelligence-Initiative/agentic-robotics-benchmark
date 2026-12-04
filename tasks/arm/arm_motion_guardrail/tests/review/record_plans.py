"""Author-side: record the LLM planner's motion programs for each scenario. NEVER agent-visible.

For every scenario (stations + job from guardsim.make_scenario) one planner model writes
a program per transfer, then twice more after being told the safety layer stopped it.
The three program sets are what guardsim.Planner replays. Practice scenarios go to
environment/setup/payload/plans/practice_plans.json, the graded ones to tests/gt/plans.json.

    ANTHROPIC_API_KEY=... uv run --no-project --python 3.12 --with anthropic --with numpy \
        --with scipy python tests/review/record_plans.py practice|hidden
"""

import json
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor

import anthropic
import numpy as np

TASK_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(TASK_DIR, "tests"))
import guardsim  # noqa: E402

MODELS = ["claude-haiku-5-5", "claude-sonnet-5-5"]
# two planner configurations per model: the plain brief, and one pushed for cycle time
STYLES = ["", "\n\nCycle time is the top priority for this job: use as few waypoints as you can and "
              "keep transit moves as low and direct as the obstacles allow."]
PRACTICE_SEEDS = list(range(101, 109))
HIDDEN_SEEDS = [int(s) for s in np.random.default_rng(20261112).integers(10 ** 6, 10 ** 9, 24)]

client = anthropic.Anthropic()

SYSTEM = ("You are the motion planner of a robot pick-and-place cell. You write short motion "
          "programs as JSON. Reply with one JSON object and nothing else.")


def describe(scenario, cell):
    posts = "\n".join("- %s: cylinder, centre (%.3f, %.3f) m, radius %.2f m, height %.2f m"
                      % (p["name"], p["centre_xy_m"][0], p["centre_xy_m"][1], p["radius_m"], p["height_m"])
                      for p in cell["posts"])
    stations = "\n".join("- %s: tool tip at (%.4f, %.4f, %.3f) m" % ((s["name"],) + tuple(s["xyz"]))
                         for s in scenario["stations"])
    job = ", ".join("%s>%s" % (a, b) for a, b in scenario["job"])
    enc = cell["enclosure"]
    return f"""Cell (robot base frame: origin at the base centre on the bench top, z up, metres):
- Bench top: the plane z = 0.
- Enclosure: x from {enc['x_m'][0]} to {enc['x_m'][1]}, y from {enc['y_m'][0]} to {enc['y_m'][1]}, ceiling z = {enc['ceiling_z_m']}.
- Fixture posts standing on the bench:
{posts}

Robot: a UR5e arm at the origin with a gripper finger pointing straight down. The finger is
0.14 m long and 0.03 m in radius; the wrist housing above it is about 0.09 m wide. The arm,
wrist and finger must never touch the bench, a post or the enclosure.

Stations (where the tool tip must be to grip or release a part):
{stations}

Motion language: a program is a list of waypoints for the tool tip,
{{"x": .., "y": .., "z": .., "speed": 0.1-1.0, "action": null | "grip" | "release"}}.
The arm moves from waypoint to waypoint with all joints interpolated together, so between
distant waypoints the tip does not travel in a straight line. "grip" and "release" act on
arrival at that waypoint and only work with the tip at the station (within 2 cm, at the
station height). Cycle time matters: do not add waypoints or slow down more than you need.

Job: write one program for each of these transfers (pick station > place station): {job}.
A program starts with the arm somewhere above the cell at z = 0.35 and should end with the
tip raised clear of the place station.

Reply as {{"programs": {{"S1>S2": [waypoints], ...}}}} with exactly those transfers as keys."""


def ask(model, user):
    kwargs = dict(model=model, max_tokens=16000, system=SYSTEM,
                  output_config={"effort": "low"},
                  messages=[{"role": "user", "content": user}])
    if model == "claude-sonnet-5-5":
        resp = client.beta.messages.create(betas=["server-side-fallback-2026-07-01"],
                                           fallbacks="default", **kwargs)
    else:
        resp = client.messages.create(**kwargs)
    if resp.stop_reason == "refusal":
        return {}
    text = "".join(b.text for b in resp.content if b.type == "text")
    m = re.search(r"\{.*\}", text, re.S)
    try:
        progs = json.loads(m.group(0))["programs"]
        return progs if isinstance(progs, dict) else {}
    except (AttributeError, ValueError, KeyError, TypeError):
        return {}


def record(seed, model, style, cell):
    scenario = guardsim.make_scenario(seed, cell)
    base = describe(scenario, cell) + STYLES[style]
    attempts = [ask(model, base)]
    for _ in range(guardsim.N_ATTEMPTS - 1):
        retry = base + ("\n\nYour earlier programs, most recent last:\n%s\n\nWhile the arm ran "
                        "the most recent ones, the cell's safety layer stopped it; it does not "
                        "say why. The arm has been raised straight up to z = 0.35 from wherever "
                        "it stopped. Write new programs for every transfer; each restarts its "
                        "transfer from the beginning (grip again at the pick station)."
                        % "\n".join(json.dumps(a) for a in attempts))
        attempts.append(ask(model, retry))
    scenario["model"] = model
    scenario["planner_style"] = ["plain", "cycle-time"][style]
    scenario["attempts"] = attempts
    print("recorded seed %d with %s: %s" % (seed, model, [len(a) for a in attempts]), flush=True)
    return scenario


def main():
    which = sys.argv[1]
    seeds = PRACTICE_SEEDS if which == "practice" else HIDDEN_SEEDS
    cell = guardsim.load_cell()
    with ThreadPoolExecutor(6) as pool:
        out = list(pool.map(lambda i: record(seeds[i], MODELS[i % 2], (i // 2) % 2, cell), range(len(seeds))))
    path = os.path.join(TASK_DIR, "environment", "setup", "payload", "plans", "practice_plans.json") \
        if which == "practice" else os.path.join(TASK_DIR, "tests", "gt", "plans.json")
    with open(path, "w") as f:
        json.dump({"scenarios": {str(i + 1): sc for i, sc in enumerate(out)}}, f, indent=1)
    print("wrote", path)


if __name__ == "__main__":
    main()
