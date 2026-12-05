"""Run the flight computer against each deployment and aggregate mission outcomes."""

import json
from copy import copy
from math import isfinite
from pathlib import Path
import subprocess
import sys

from robotics_grader import (ProbeLock, Solver, SolverAborted, SolverMissing, VerifierDeadline,
                            ratio_rewards, read_anchor, seed_rng, stage_config, write_verdict, zero_verdict)
from robotics_grader.stage import agent_home, deprivileged
from sim import Mission

HERE = Path(__file__).resolve().parent


def flight_environment():
    return {'PATH': '/opt/venv/bin:/usr/local/bin:/usr/bin:/bin', 'HOME': agent_home(), 'LANG': 'C.UTF-8'}


class FlightComputer(Solver):
    def _spawn(self):
        return deprivileged(['bash', self.entry], cwd=self.submission, stdin=subprocess.PIPE,
                            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, encoding='utf-8', errors='replace', bufsize=1,
                            env=flight_environment(), start_new_session=True)

    def _exchange(self, message):
        reply = super()._exchange(message)
        if message['type'] == 'reset' and reply.get('ok') is not True:
            raise SolverAborted('expected ok=true on reset')
        if message['type'] == 'act':
            check_action(reply.get('action'))
        return reply


def check_action(action):
    if not (isinstance(action, list) and len(action) == 4 and
            all(type(value) in (int,float) and -1 <= value <= 1 and isfinite(value) for value in action)):
        raise SolverAborted('four normalized thrust commands required')


def evaluate(solver, sites, config, rng):
    lock = ProbeLock(rng, rate=config['probe_rate'], pass_fraction=config['probe_pass_fraction'])
    results = []
    for site in sites:
        mission = Mission(site)
        flight_record = []
        record_ticks = int(rng.uniform(100, 360))
        try:
            solver.reset()
            while mission.status == 'running':
                obs = mission.observe()
                if mission.step < record_ticks:
                    alternate = None
                    if lock.due() or mission.step == record_ticks-1:
                        shifted = copy(mission)
                        shifted.y += rng.uniform(-.35,.35)
                        shifted.z += rng.uniform(-.16,.16)
                        shifted.rate += rng.uniform(-.09,.09)
                        shifted.yaw_rate += rng.uniform(-.09,.09)
                        alternate = shifted.observe()
                    flight_record.append((obs,alternate))
                mission.advance(solver.act(mission.step, obs))
            result = mission.result()
            solver.reset()
            for tick,(obs,alternate) in enumerate(flight_record):
                if alternate is None:
                    solver.act(tick,obs)
                else:
                    lock.probe(solver,tick,obs,alternate)
        except SolverAborted as exc:
            result = {**mission.result(), 'quality': 0., 'status': 'aborted', 'error': str(exc)}
            print(str(exc), file=sys.stderr)
        results.append({**result,'leg':mission.leg})
    return results, lock


def main():
    anchor, meta = read_anchor()
    config = stage_config()
    sites = json.loads((HERE/'hidden/episodes.json').read_text())['sites']
    subprocess.run([sys.executable, '-IB', str(HERE/'numerics_check.py')], env=flight_environment(),
                   cwd=HERE, check=True, timeout=30)
    try:
        solver = FlightComputer(step_timeout=config['step_timeout_s'])
    except (SolverMissing, SolverAborted) as exc:
        write_verdict(zero_verdict(str(exc), anchored=anchor is not None))
        return
    try:
        results, lock = evaluate(solver, sites, config, seed_rng())
    finally:
        solver.close()
    if all(row['status'] == 'aborted' for row in results):
        write_verdict(zero_verdict(results[0]['error'], anchored=anchor is not None, extra={'aborted': len(results)}))
        return
    metric = sum(row['quality'] for row in results)/len(sites)
    extra = {status:sum(row['status']==status for row in results) for status in ('docked','depleted','collision','timeout','aborted')}
    extra.update(inspected=sum(row['inspected'] for row in results), stations=sum(row['stations'] for row in results),
                 coverage=sum(row['coverage'] for row in results)/len(sites), probe_pairs=lock.total, probe_passed=lock.passed)
    for sign, name in ((-1,'port'),(1,'starboard')):
        group = [row for row in results if row['leg']==sign]
        if group:
            extra[f'{name}_quality'] = sum(row['quality'] for row in group)/len(group)
            extra[f'{name}_docked'] = sum(row['status']=='docked' for row in group)
    write_verdict(ratio_rewards(metric, anchor, cap=config['scoring_cap'], full_at=meta['full_at'],
                               locks_ok=lock.total > 0 and lock.ok, metric_name=meta['metric'], extra=extra))


if __name__ == '__main__':
    with VerifierDeadline(3540, lambda _: write_verdict(zero_verdict('flight computer deadline', anchored=True))):
        main()
