"""Check the public-observation controller's commissioning routine, not full missions."""

import argparse
import json
from pathlib import Path
import sys

task = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(task / "solution"))
sys.path.insert(0, str(task / "tests"))
from controller import Baseline
from ego_sim import Simulation

if __name__ == "__main__":
    pp = argparse.ArgumentParser()
    pp.add_argument("--seeds", type=int, nargs="+", required=True)
    ns = pp.parse_args()
    meta = json.loads(
        (task / "environment/setup/payload/practice-home.json").read_text()
    )
    for seed in ns.seeds:
        sim = Simulation(seed)
        try:
            agent = Baseline(meta)
            while sim.t < 90:
                sim.advance(agent.act(sim.t, sim.observation()))
                if agent.depot.phase == "done":
                    break
            print(
                json.dumps(
                    {
                        "seed": seed,
                        "ticks": sim.t,
                        "axis_votes": agent.depot.votes.tolist(),
                        "inferred_axis": agent.depot.u.round(2).tolist(),
                        "actual_axis": sim.home.axis,
                        **sim.result(),
                    }
                ),
                flush=True,
            )
        finally:
            sim.close()
