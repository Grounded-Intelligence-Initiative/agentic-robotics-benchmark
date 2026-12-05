"""Fingerprint a commissioning manoeuvre at sensor resolution and a linearized pitch step."""

from base64 import b64decode
from hashlib import sha256
import json
from math import sin
import os
from pathlib import Path
import platform
import sys

import numpy as np
import scipy
from scipy.linalg import expm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sim import DT, Mission


def fingerprint():
    mission = Mission(5172287873554729977)
    digest = sha256()
    def sample(values):
        digest.update(np.rint(np.asarray(values)*10000).astype('<i8').tobytes())

    sample(expm(DT*np.array([[0., 1.], [-1.85, -1.42]])))
    for tick in range(120):
        obs = mission.observe()
        sample([mission.x, mission.y, mission.z, mission.theta, mission.psi, mission.wh])
        digest.update(b64decode(obs['sonar']['range_mm']))
        digest.update(b64decode(obs['sonar']['intensity_u8']))
        sample([obs['cp_mv'], obs['cp_axial_mv'], obs['cp_delta_mv'], obs['optical_albedo'], obs['optical_delta'], *obs['flow_band_pa2']])
        if obs['dvl']['valid']:
            sample(obs['dvl']['altitudes_m'])
        level = .72*(12-obs['pressure_depth_m'])
        mission.advance([.34+.08*sin(tick*.1), .34-.08*sin(tick*.1), level-.02, level+.02])
    return {'numpy': np.__version__, 'scipy': scipy.__version__, 'trajectory_sha256': digest.hexdigest()}


def check():
    if sys.platform.startswith('linux') and platform.machine() == 'x86_64':
        from numpy._core._multiarray_umath import __cpu_dispatch__, __cpu_features__
        expected_env = {'OPENBLAS_CORETYPE': 'Haswell', 'OPENBLAS_L2_SIZE': '256',
                        'OPENBLAS_NUM_THREADS': '1', 'OMP_NUM_THREADS': '1'}
        disabled = set(os.environ.get('NPY_DISABLE_CPU_FEATURES', '').split())
        active = {name for name in __cpu_dispatch__ if __cpu_features__[name]}
        if (any(os.environ.get(key) != value for key, value in expected_env.items()) or
                disabled != set(__cpu_dispatch__) - {'X86_V3'} or active - {'X86_V3'}):
            raise RuntimeError('CPU dispatch or thread settings differ from the flight image')
    expected = json.loads(Path(__file__).with_name('numerics.json').read_text())
    actual = fingerprint()
    if expected != actual:
        raise RuntimeError(f'numerics mismatch: expected {expected}, observed {actual}')


if __name__ == '__main__':
    check()
