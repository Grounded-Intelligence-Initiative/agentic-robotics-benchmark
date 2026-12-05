"""Record sensor frames and helm commands during six commissioning runs."""

import json
from math import atan, atan2, hypot, pi
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sim import DT, Mission, clamp, wrap


SITES = {'Sable': 16875570881823320915, 'Skerry': 16095939907403026573,
         'Narrows': 4567307570927660478, 'Saddle': 13397417573691528896,
         'Shoal': 13047714042857827568, 'Sound': 13549669985718268340}


def helm(mission, obs, trim):
    center, axis, bed, slope, *_ = mission.section()
    lateral = center-mission.y
    height = 1.48
    scan = False
    if not mission.end_seen:
        for pos,kind in mission.stations:
            if -1.3<pos-mission.x<4.5:
                lateral += (0.,-.78,.78,0.)[kind]*hypot(1,slope)
                height = (.99,.78,.78,.95)[kind]
                scan = pos-mission.x<2.
                break
    if any(abs(mission.x-px)<4.5 for px,_,_ in mission.arches):
        height = min(height,1.12)
    for px,py,_ in mission.risers:
        look = mission.x+(-2.5 if mission.end_seen else 2.5)
        weight = clamp(1-(abs(look-px)-2)/4,0,1)
        lateral += weight*(py+1.6+slope*(mission.x-px)-center)
    desired = atan(slope)+clamp(.66*lateral,-.85,.85)
    if mission.end_seen:
        desired = pi+atan(slope)-clamp(.55*lateral,-.7,.7)
    speed = .92 if abs(wrap(desired-mission.psi))<.65 else .20
    if scan:
        speed = .23
    if mission.end_seen and mission.x<6:
        desired = pi+clamp(atan2(mission.y,max(.5,.4*mission.x)),-.55,.55)
        speed = clamp((mission.x+.2)*.4,0,.85)
        if abs(mission.y)<.09 and mission.x<1.:
            desired = pi
    forward = obs['dvl']['velocity_mps'][0] if obs['dvl']['valid'] else speed
    surge = .25*speed+.62*(speed-forward)
    yaw = 1.2*wrap(desired-mission.psi)-obs['imu']['gyro_radps'][2]
    depth = 12. if mission.end_seen and mission.x<5 else min(axis-.34-height,bed-1.20)
    heave = .92*(depth-obs['pressure_depth_m'])-.60*mission.vz
    trim[0] = clamp(trim[0]-.055*mission.theta,-.4,.4)
    pitch = trim[0]-1.6*mission.theta-.8*obs['imu']['gyro_radps'][1]
    return [round(clamp(value,-1,1)*40)/40 for value in (surge+yaw,surge-yaw,heave-pitch,heave+pitch)]


def main(home):
    for label,site in SITES.items():
        mission = Mission(site, bench=True)
        frames, commands = [], []
        trim = [0.]
        while mission.status=='running':
            obs = mission.observe()
            command = helm(mission,obs,trim)
            frames.append(json.dumps(obs,separators=(',',':')))
            commands.append(command)
            mission.advance(command)
        np.savez_compressed(home/'practice_logs'/f'{label}.npz', site=label,
                            nominal_length_m=5*round(mission.length/5), outcome=mission.status,
                            time_s=DT*np.arange(len(frames)), observations=frames, commands=commands)


if __name__ == '__main__':
    main(Path(sys.argv[1]))
