"""Repeat a valve transient and a modal inverse at fixed reporting precision."""

import hashlib
import json
import os
import platform

import numpy as np
import scipy
from scipy.linalg import lstsq

import sim


def fingerprint():
    job = dict(casting=73129, unit=90517, ports=4, elbow='offset', inclination_deg=35, steps=1220)
    arm = sim.Mission(job)
    digest = hashlib.sha256()
    for tick in range(130):
        obs = arm.observe()
        readings = np.r_[arm.body.ravel(), arm.curve.ravel(), arm.chamber.ravel(),
                         obs['tip_imu']['gravity_mps2'], arm.force]
        for image in obs['borescope'].values():
            digest.update(image.encode('ascii'))
        digest.update(np.rint(readings*1e6).astype('<i8').tobytes())
        phase = .071*tick + np.arange(9)*.6
        arm.advance([*(5+4*np.sin(phase)),.018,4.])
        if arm.reason:
            break
    modes = (arm.mix.T[:,None,:,None]*arm.axes[:,:,None,:]).reshape(9,6)
    inverse = lstsq(modes,np.cos(np.arange(9)*.17),lapack_driver='gelsd')[0]
    digest.update(np.rint(inverse*1e7).astype('<i8').tobytes())
    return {'fingerprint':digest.hexdigest(), 'steps':arm.step, 'numpy':np.__version__, 'scipy':scipy.__version__}


def check(stage):
    expected = json.loads((stage/'numerics.json').read_text())
    if fingerprint() != expected:
        raise RuntimeError('valve transient or modal inverse differs from recorded numerics')
    if platform.machine().lower() in ('amd64','x86_64'):
        from numpy._core._multiarray_umath import __cpu_dispatch__, __cpu_features__
        pins = {'OPENBLAS_CORETYPE':'Haswell', 'OPENBLAS_L2_SIZE':'256', 'OPENBLAS_NUM_THREADS':'1', 'OMP_NUM_THREADS':'1'}
        if any(os.environ.get(key) != value for key,value in pins.items()):
            raise RuntimeError('unexpected CPU kernel or thread settings')
        if any(__cpu_features__[key] for key in __cpu_dispatch__ if key != 'X86_V3'):
            raise RuntimeError('unexpected array dispatch')


if __name__ == '__main__':
    print(json.dumps(fingerprint(),indent=2))
