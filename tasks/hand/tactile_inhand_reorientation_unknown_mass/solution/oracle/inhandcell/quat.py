"""Quaternion helpers (w, x, y, z) and symmetry-aware orientation error."""

import numpy as np


def mul(q1, q2):
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ])


def conj(q):
    return np.array([q[0], -q[1], -q[2], -q[3]])


def normalize(q):
    return np.asarray(q, dtype=float) / np.linalg.norm(q)


def from_axis_angle(axis, angle):
    axis = np.asarray(axis, dtype=float)
    axis /= np.linalg.norm(axis)
    s = np.sin(angle / 2)
    return np.array([np.cos(angle / 2), *(s * axis)])


def to_matrix(q):
    w, x, y, z = normalize(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def from_matrix(m):
    return normalize(mj_quat_from_matrix(m))


def mj_quat_from_matrix(m):
    import mujoco as mj
    q = np.empty(4)
    mj.mju_mat2Quat(q, np.asarray(m, dtype=float).ravel())
    return q


def rotate(q, v):
    return to_matrix(q) @ np.asarray(v, dtype=float)


def geodesic(q1, q2):
    d = float(np.dot(normalize(q1), normalize(q2)))
    return 2 * np.arccos(np.clip(abs(d), 0, 1))


def sym_error(q_true, q_target, shape_sym):
    """Geodesic error minimised over the shape's symmetry group.

    ``shape_sym`` is either {"type": "finite", "quats": [...]} or
    {"type": "axis", "axis": [x, y, z]} (axisymmetric: compare axes, end flip
    included so the error is at most pi/2).
    """
    if shape_sym["type"] == "axis":
        axis = np.asarray(shape_sym["axis"], dtype=float)
        axis /= np.linalg.norm(axis)
        a = rotate(q_true, axis)
        b = rotate(q_target, axis)
        cosang = np.clip(abs(float(np.dot(a, b))), 0, 1)
        return float(np.arccos(cosang))
    return min(geodesic(q_true, mul(q_target, normalize(np.asarray(g, dtype=float))))
               for g in shape_sym["quats"])


def yaw_about(axis, angle, q):
    """Rotate q by ``angle`` about ``axis`` expressed in the rotated frame."""
    return mul(from_axis_angle(axis, angle), q)
