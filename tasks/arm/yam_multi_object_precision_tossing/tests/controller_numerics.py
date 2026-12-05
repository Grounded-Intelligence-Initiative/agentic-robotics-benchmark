"""Public arithmetic only; verifier runs this text through the controller launcher."""
import hashlib
import json
import os
import cv2
import numpy as np
from scipy import linalg, optimize, spatial


def digest(*arrays):
    h = hashlib.sha256()
    for a in arrays:
        h.update(np.asarray(a, dtype='<f8').tobytes())
    return h.hexdigest()


def fingerprint():
    x = np.arange(117, dtype=np.float64).reshape(9, 13) / 57
    a = np.sin(x) + np.cos(x ** 1.25)
    matrix = np.eye(9) + a @ a.T
    numpy_hash = digest(np.linalg.solve(matrix, np.arctan2(x, 1.5)), np.exp(x), np.log1p(x))
    fit = optimize.least_squares(lambda p: np.array([p[0] ** 2 + p[1] - 2, p[0] + 2 * p[1] - 2]), [.8, .4])
    scipy_hash = digest(linalg.solve(matrix, a), linalg.svdvals(matrix), fit.x,
                        spatial.transform.Rotation.from_rotvec([.12, -.31, .43]).as_matrix())
    image = (np.sin(np.arange(64 * 64).reshape(64, 64) / 11) + 1).astype(np.float32)
    opencv_hash = digest(cv2.matchTemplate(image, image[7:16, 9:20], cv2.TM_CCOEFF_NORMED),
                         cv2.resize(image, (31, 27), interpolation=cv2.INTER_LINEAR),
                         cv2.GaussianBlur(image, (5, 5), 1.2))
    return {'numpy': numpy_hash, 'scipy': scipy_hash, 'opencv': opencv_hash,
            'pins': {k: os.environ.get(k) for k in ('OPENBLAS_CORETYPE', 'OPENBLAS_L2_SIZE',
                     'OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'NPY_DISABLE_CPU_FEATURES', 'OPENCV_IPP')}}


if __name__ == '__main__':
    print(json.dumps(fingerprint(), sort_keys=True))
