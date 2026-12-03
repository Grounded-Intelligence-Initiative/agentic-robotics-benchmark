"""Drive the valve controller over stdio, measuring inspection and return per cast."""

import copy
import json
import subprocess
from pathlib import Path

import numpy as np

import sim
from numerics_check import check
from robotics_grader import (ProbeLock, Solver, SolverAborted, SolverMissing, VerifierDeadline,
                             ratio_rewards, read_anchor, seed_rng, stage_config, write_verdict, zero_verdict)
from robotics_grader.stage import deprivileged, stage_dir


class ValveBank(Solver):
    max_processes = 64

    def _spawn(self):
        return deprivileged(['/bin/bash', self.entry], cwd=self.submission,
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                            bufsize=1, text=True, start_new_session=True,
                            env={'PATH':'/opt/venv/bin:/usr/bin:/bin', 'HOME':'/home/user', 'LANG':'C.UTF-8'})

    def _exchange(self, message):
        reply = super()._exchange(message)
        if message['type'] == 'reset' and reply.get('ok') is not True:
            raise SolverAborted('reset requires ok=true')
        if message['type'] == 'act':
            reply['action'] = command(reply.get('action'))
        return reply


def command(reply):
    if not isinstance(reply,list) or len(reply) != 11 or any(type(val) not in (float,int) for val in reply):
        raise SolverAborted('expected nine pressures, feed and acquisition azimuth')
    try:
        values = np.asarray(reply,dtype=float)
    except OverflowError as exc:
        raise SolverAborted('valve value outside numeric range') from exc
    if not np.isfinite(values).all():
        raise SolverAborted('nonfinite valve or stage setpoint')
    return np.clip(values,[0.]*9+[-.1,-4.],[120.]*9+[.1,4.]).tolist()


def load_frame(mission, rng):
    loaded = copy.copy(mission)
    moment = np.array([rng.uniform(-.38,.38),rng.uniform(-.38,.38)])
    loaded.curve = mission.curve + np.array([.18,.35,.7])[:,None]*moment
    loaded.body = mission.body.copy()
    loaded.body[:,:2] += .5*sim.LENGTH**2*(loaded.curve-mission.curve)
    tangent = mission.camera[:,2]
    loaded.camera = sim.frame(tangent[:2]/tangent[2]+sim.LENGTH*(loaded.curve[-1]-mission.curve[-1]))
    return loaded.observe()


def evaluate(bank, episodes, rng, fraction):
    lock = ProbeLock(rng,pass_fraction=fraction)
    results = []
    for index, job in enumerate(episodes):
        mission = sim.Mission(job)
        sample = int(rng.uniform(285,375)) if index % 3 == 0 else -1
        history = []
        comparison = None
        fallback = None
        try:
            bank.reset()
            while mission.reason is None:
                tick = mission.step
                obs = mission.observe()
                action = bank.act(tick,obs)
                if sample >= 0 and comparison is None:
                    if tick in (0,90,180):
                        fallback = tick,load_frame(mission,rng),action
                    moving = abs(obs['stage_vel_mps']) > .012
                    if tick >= sample and (moving or tick >= sample+128):
                        comparison = tick,load_frame(mission,rng),action
                    else:
                        history.append(obs)
                mission.advance(action)
            comparison = comparison or fallback
            if comparison is not None:
                bank.reset()
                sample,alternate,actual = comparison
                for tick, obs in enumerate(history[:sample]):
                    bank.act(tick,obs)
                lock.record(bank.act(sample,alternate),actual)
        except SolverAborted:
            mission.reason = 'protocol'
        results.append(mission.result())
    return results, lock


def main():
    stage = Path(stage_dir())
    check(stage)
    config = stage_config()
    value, meta = read_anchor()
    try:
        with ValveBank(step_timeout=config['step_timeout_s']) as bank:
            episodes = json.loads((stage/'hidden/episodes.json').read_text())
            results, lock = evaluate(bank,episodes,seed_rng(),config['probe_pass_fraction'])
    except (SolverMissing,SolverAborted) as exc:
        write_verdict(zero_verdict(str(exc),anchored=value is not None))
        return
    metric = sum(row['raw'] for row in results)/len(results)
    extra = {'conduits':len(results), 'clean':sum(row['raw']==1 for row in results), 'inspected':sum(row['inspected'] for row in results),
             'ports':sum(row['ports'] for row in results), 'retracted':sum(row['retracted'] for row in results),
             'wall_stops':sum(row['reason']=='wall' for row in results),
             'strain_stops':sum(row['reason']=='strain' for row in results),
             'peak_n':max(row['peak_n'] for row in results), 'protocol_errors':sum(row['reason']=='protocol' for row in results),
             'probe_pairs':lock.total, 'probe_responses':lock.passed}
    if extra['protocol_errors'] == len(results):
        write_verdict(zero_verdict('controller protocol failed on every deployment',anchored=value is not None,extra=extra))
        return
    write_verdict(ratio_rewards(metric,value,cap=config['scoring_cap'],higher_is_better=True,
                                metric_name=meta['metric'],locks_ok=lock.ok and lock.total>0,
                                full_at=meta['full_at'],extra=extra))


if __name__ == '__main__':
    with VerifierDeadline(3500,lambda _:write_verdict(zero_verdict('controller deadline',anchored=True))):
        main()
