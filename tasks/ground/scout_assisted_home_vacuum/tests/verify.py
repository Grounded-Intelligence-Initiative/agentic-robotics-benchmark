"""Evaluate an unprivileged submitted policy on hidden continuous apartments."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ego_sim import Simulation
from robotics_grader import (
    Solver,
    SolverAborted,
    SolverMissing,
    ratio_rewards,
    read_anchor,
    seed_rng,
    stage_config,
    write_verdict,
    zero_verdict,
)


def evaluation_homes(rng, count):
    # Layouts and orders are independent. Every six-home test contains all four
    # orders without making their sequence or the two extras predictable.
    dispatch = []
    while len(dispatch) < count:
        dispatch.extend(sorted(range(4), key=lambda _: rng.seed(bits=64)))
    dispatch = sorted(dispatch[:count], key=lambda _: rng.seed(bits=64))
    return [(rng.seed(bits=64), order) for order in dispatch]


def main():
    cfg = stage_config()
    anchor, meta = read_anchor()
    rng = seed_rng()
    try:
        solver = Solver(step_timeout=cfg["step_timeout_s"])
    except (SolverMissing, SolverAborted) as err:
        write_verdict(zero_verdict(reason=str(err), anchored=anchor is not None))
        return
    rows = []
    aborted = 0
    try:
        for layout, order in evaluation_homes(rng, cfg["episodes"]):
            sim = Simulation(layout, cfg["ticks"], cfg["flight_ticks"], order_key=order)
            try:
                solver.reset()
                while sim.t < sim.budget:
                    action = solver.act(sim.t, sim.observation())
                    try:
                        sim.advance(action)
                    except ValueError as err:
                        raise SolverAborted(str(err)) from err
                    if sim.result()["success"]:
                        break
                rows.append(sim.result())
            except SolverAborted:
                aborted += 1
                rows.append({})
            finally:
                sim.close()
    finally:
        solver.close()
    n = len(rows)

    def avg(k):
        return sum(float(row.get(k, 0)) for row in rows) / n

    write_verdict(
        ratio_rewards(
            avg("success"),
            anchor,
            higher_is_better=True,
            full_at=meta["full_at"],
            metric_name="full_mission_rate",
            extra={
                "episodes": n,
                "episodes_aborted": aborted,
                "full_success_rate": avg("success"),
                "mean_milestone_score": avg("score"),
                "mean_verified_photos": avg("verified_photos"),
                "ordered_service_rate": avg("in_order"),
                "mean_clean_fraction": avg("clean_fraction"),
                "carton_staged_rate": avg("staged"),
                "carton_parked_rate": avg("parked"),
                "mean_treatment_preserved": avg("treatment_preserved"),
            },
        )
    )


if __name__ == "__main__":
    main()
