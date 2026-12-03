"""Record three saddle excitation traces and three guided conduit traversals."""

import json
import sys
from pathlib import Path

import numpy as np

from sim import ARM, DT, LENGTH, Mission


def excite(tick, index):
    clock = tick-43
    phase = np.arange(9)*1.7+index
    if clock<0:
        return np.zeros(9)
    if clock%200<86:
        pulses = np.sin(np.floor(clock/(5+np.arange(9)%4))*2.13+phase)
        return 8.+21.*(pulses>0)+6.*np.sin(.075*clock+phase)
    if clock%200<151:
        return 20.+15.*np.sin(.019*clock+.00023*(clock%200)**2+phase)
    triangle = 1.-np.abs((clock/(8.+np.arange(9)%4)+phase)%4.-2.)
    return 23.+19.*triangle


class MetrologyStand:
    def __init__(self, mission):
        source = mission.mix.T[:,None,:,None]*mission.axes[:,:,None,:]
        self.inverse = np.linalg.pinv(source.reshape(9,6))
        self.returning = False
        self.stations = np.array([point[2]+normal[2]*mission.tube.radius[mission.tube.index(point[2])]
                                  for point,normal in mission.tube.ports])

    def action(self, mission):
        tube = mission.tube
        station = mission.stage
        if mission.step<70:
            return [*excite(mission.step,tube.branch),0.,4.]
        pending = np.flatnonzero(~mission.done)
        destination = self.stations[pending[0]] if len(pending) else tube.end-.006
        if mission.capped and not len(pending):
            self.returning = True
        if self.returning:
            destination = .025
            if station<.035:
                return [0.]*10+[4.]
        feed = np.clip(3.4*(destination-station),-.023,.023)
        ends = station+feed*.12-ARM+LENGTH
        center = tube.slice(ends,tube.branch,'xy')
        offset = tube.offset[tube.index(ends)]
        away = (np.exp(-((ends[:,None]-tube.slag_z)/tube.slag_w)**2)*tube.slag_h)@tube.slag_dir
        targets = center+.93*offset-.45*away
        roots = ends-LENGTH
        position = tube.slice(roots,tube.branch,'xy')
        tangent = tube.slice(roots,tube.branch,'slope')
        bend = 2.*((targets-position)/LENGTH-tangent)/LENGTH
        bend[1:] -= .18*.87*offset[:-1]/(.5*LENGTH**2)
        field = mission.down[mission.step]
        weight = mission.flex*(field[:2]+field[2]*(mission.eccentric-tangent))
        pressure = ((bend-weight).ravel()@self.inverse).reshape(3,3)
        null = 1./mission.gain
        pressure += (14.-np.min(pressure/null,axis=1,keepdims=True)*null.mean(axis=1,keepdims=True))*null/null.mean(axis=1,keepdims=True)
        pressure -= mission.drag*mission.memory
        valves = pressure+1.1*(pressure-mission.chamber)
        valves[mission.leak] /= 1-mission.loss
        aim = 4.
        if len(pending) and abs(station-destination)<.025:
            ray = (tube.ports[pending[0],0]-mission.body[-1])@mission.camera
            aim = np.arctan2(ray[1],ray[0])
            feed = np.clip(3.4*ray[2],-.023,.023)
        return [*np.clip(valves,0,120).ravel(),float(feed),aim]


def main(home):
    rng = np.random.default_rng(6921)
    for index, tilt in enumerate([0,90,-45,45,-90,0]):
        job = dict(casting=int(rng.integers(2**40)),unit=int(rng.integers(2**40)),
                   inclination_deg=tilt,ports=4+index%2,elbow=('helix','sweep','offset')[index%3],steps=1250)
        mission = Mission(job)
        stand = MetrologyStand(mission)
        rows = {key:[] for key in ('observation','action','tip_xyz_m')}
        traverse = index>=3
        while not mission.reason and mission.step<(mission.limit if traverse else 450+index*50):
            action = stand.action(mission) if traverse else [*excite(mission.step,index),0.,4.]
            readings = (json.dumps(mission.observe(),separators=(',',':')),action,
                        mission.body[-1]+rng.normal(0,.00008,3))
            for series,value in zip(rows.values(),readings):
                series.append(value)
            mission.advance(action)
        outcome = {'termination':mission.reason or 'saddle cycle complete','retracted':mission.returned,
                   'ports_inspected':int(mission.done.sum()),'ports_planned':len(mission.done)}
        np.savez_compressed(home/'practice_logs'/f'conduit_{index:02d}.npz',**rows,time_s=np.arange(mission.step)*DT,
                            unit_label=f'Service {index:02d}',outcome=json.dumps(outcome))


if __name__=='__main__':
    main(Path(sys.argv[1]))
