"""Numerics fingerprint of the live range (verify / maintainers only; run by verify.py before anything is graded).

    /opt/venv/bin/python3 -I numerics_check.py        # prints one JSON line: {"fingerprint": sha256, ...}

The range's own arithmetic is not all MuJoCo's: the camera's rays are turned into the world with NumPy (a BLAS
product), the shading, the wrench's noise and the package bookkeeping are NumPy too, and OpenBLAS and NumPy pick
their kernels and loops by CPU. Measured by this task's validator: with OpenBLAS switched to its Haswell kernels and
NumPy's AVX-512 loops disabled, one reference episode applied other actions than on the same AVX-512 host unpinned
(contained at 1228.0 s instead of 1226.3 s), and with the variables given to the grader's process alone they
differed again. The image pins both, for the grader and for a controller's Python (environment/Dockerfile: a .pth
sets OPENBLAS_CORETYPE=Haswell, one BLAS thread and NPY_DISABLE_CPU_FEATURES for numpy 2.2).

This check runs STEPS control steps of one lab that is nobody's (a seed of its own, never a graded one) under a
fixed script of actions built from integers (the cart drives and turns, the arm moves, the latch closes on nothing,
the camera takes pictures) and hashes every state, every observation's wrench and every picture. It also hashes a
set of NumPy and SciPy results (math_parts) computed by a Python started as the grader starts a controller's run.sh:
with PATH, HOME and LANG only, so that the pins come from the image's .pth alone.

The fingerprint is the sha256 of both. verify.py compares it with tests/numerics.json and refuses to grade (a task
error) on a machine that does not reproduce it; the report names the part that differs.

    /opt/venv/bin/python3 -I numerics_check.py --write numerics.json     # a maintainer, after a change of the range
"""

import hashlib
import json
import os
import subprocess
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402

CONTROLLER_ENV = {"PATH": "/opt/venv/bin:/usr/local/bin:/usr/bin:/bin", "HOME": "/tmp", "LANG": "C.UTF-8"}
MATH_TIMEOUT_S = 120.0
SEED = 20261201
STEPS = 300


def math_parts():
    """Hashes of NumPy and SciPy floating-point results on fixed data built from integers: the functions a
    controller's own arithmetic is made of (elementary functions in both float types, sums, linear algebra small and
    large, filters, fits). A part that differs between two machines names the library that computes differently."""
    out = {}

    def put(name, *xs):
        h = hashlib.sha256()
        for x in xs:
            a = np.ascontiguousarray(x)
            h.update(str(a.dtype).encode())
            h.update(a.tobytes())
        out[name] = h.hexdigest()[:16]

    i = np.arange(1, 4097, dtype=np.int64)
    x = ((i * 2654435761) % 1000003).astype(np.float64) / 1000003.0          # (0, 1)
    y = ((i * 40503 + 977) % 999983).astype(np.float64) / 999983.0
    s = 6.0 * x - 3.0
    t = 6.0 * y - 3.0
    for dt in (np.float64, np.float32):
        a, b, u, v = s.astype(dt), t.astype(dt), x.astype(dt), y.astype(dt)
        tag = np.dtype(dt).name
        put("trig_" + tag, np.sin(a), np.cos(a), np.tan(a), np.arctan(a), np.arctan2(a, b), np.arcsin(2 * u - 1),
            np.arccos(2 * v - 1))
        put("exp_" + tag, np.exp(a), np.expm1(a), np.log(u + dt(1e-3)), np.log1p(u), np.log2(u + dt(1e-3)),
            np.log10(u + dt(1e-3)), np.power(u + dt(0.1), b), np.tanh(a), np.sinh(a), np.cosh(a), np.cbrt(a),
            np.sqrt(u), np.hypot(a, b))
        for n in (7, 64, 781, 4096):
            put("red_%s_%d" % (tag, n), a[:n].sum(), a[:n].mean(), a[:n].std(), np.dot(a[:n], b[:n]),
                np.linalg.norm(a[:n]), np.cumsum(a[:n]), np.median(a[:n]))
    for n in (3, 40, 781, 2500):
        p = np.column_stack([s[:n], t[:n]]) * 0.06 + np.array([0.47, -0.13])
        A = np.column_stack([2 * p[:, 0], 2 * p[:, 1], np.ones(n)])
        bb = (p ** 2).sum(1)
        mu = p.mean(0)
        C = np.cov((p - mu).T) if n > 3 else np.eye(2)
        K = np.array([[415.7, 0, 320.0], [0, 415.7, 240.0], [0, 0, 1.0]])
        d = np.linalg.solve(K, np.column_stack([p * 500, np.ones(n)]).T)
        put("lin_%d" % n, np.linalg.lstsq(A, bb, rcond=None)[0] if n > 3 else 0.0, d, K @ d, np.linalg.eigh(C)[0],
            np.abs(np.linalg.eigh(C)[1]), (p - mu) @ np.array([0.6, 0.8]), np.linalg.norm(p - mu, axis=1),
            np.linalg.svd(A, compute_uv=False), np.linalg.pinv(A[:50]) if n > 3 else 0.0)
    M = np.outer(s[:400], t[:400]) + np.eye(400) * 5
    put("big", M @ M, np.linalg.inv(M[:64, :64] + np.eye(64) * 50),
        np.linalg.solve(M[:300, :300] + np.eye(300) * 60, t[:300]), M.astype(np.float32) @ M.astype(np.float32))
    try:
        import scipy.linalg as sl
        import scipy.ndimage as nd
        import scipy.optimize as so
        p = np.column_stack([s[:781], t[:781]])
        A = np.column_stack([p, np.ones(781)])
        r = so.least_squares(lambda q: np.hypot(p[:, 0] - q[0], p[:, 1] - q[1]) - q[2], [0.1, 0.1, 1.0])
        put("scipy", sl.lstsq(A, s[781:1562])[0], sl.eigh(A.T @ A)[0], sl.svd(A, compute_uv=False), r.x,
            nd.gaussian_filter(M[:64, :64], 1.5), sl.expm(M[:6, :6] / 50))
    except ImportError:
        out["scipy"] = "absent"
    return out


if __name__ == "__main__" and sys.argv[1:] == ["--math"]:
    import warnings
    warnings.simplefilter("ignore")
    print(json.dumps(math_parts(), sort_keys=True))
    sys.exit(0)

import lab_sim as S  # noqa: E402


def script():
    """STEPS actions from integer arithmetic only: the cart drives forward and turns, the arm's joints swing about the
    start pose, the latch closes and opens, and every 25th step asks for a picture."""
    from cart_model import TRAVEL_Q
    out = []
    for k in range(STEPS):
        q = [float(TRAVEL_Q[j]) + 0.002 * ((k * (j + 3)) % 41 - 20) for j in range(7)]
        base = [0.25 if k < 200 else 0.0, 0.05 * ((k // 50) % 3 - 1), 0.3 if 120 <= k < 180 else 0.0]
        out.append({"q": q, "base": base, "latch": int((k // 40) % 2), "look": int(k % 25 == 0)})
    return out


def simulation_hash():
    env = S.LabEnv()
    obs = env.reset(SEED)
    h = hashlib.sha256()
    for a in script():
        obs, done = env.step(a)
        d = env.data
        h.update(np.ascontiguousarray(d.qpos).tobytes())
        h.update(np.ascontiguousarray(d.qvel).tobytes())
        h.update(np.asarray(obs["wrench"], np.float64).tobytes())
        if obs["camera"] is not None:
            h.update(json.dumps(obs["camera"], sort_keys=True).encode())
        if done:
            break
    return h.hexdigest()


def controller_math():
    """math_parts() in a Python started as a controller is: the image's interpreter with PATH, HOME and LANG only."""
    r = subprocess.run([sys.executable, "-I", os.path.abspath(__file__), "--math"], env=dict(CONTROLLER_ENV),
                       stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=MATH_TIMEOUT_S, cwd="/")
    return json.loads(r.stdout.decode("utf-8", "replace").strip().splitlines()[-1])


def main():
    sim = simulation_hash()
    parts = controller_math()
    h = hashlib.sha256()
    h.update(sim.encode())
    h.update(json.dumps(parts, sort_keys=True).encode())
    report = {"fingerprint": h.hexdigest(), "simulation": sim, "math": parts, "seed": SEED, "steps": STEPS,
              "what": "fingerprint: sha256 of `simulation` (the sha256 of qpos, qvel, the wrench and the pictures "
                      "after each of the script's control steps) and of `math` (hashes of NumPy and SciPy results "
                      "from a Python started as a controller is): tests/numerics_check.py"}
    if sys.argv[1:2] == ["--write"]:
        with open(sys.argv[2], "w") as fh:
            json.dump(report, fh, indent=1, sort_keys=True)
            fh.write("\n")
    else:
        try:
            with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "numerics.json")) as fh:
                ref = json.load(fh)
            report["differs"] = sorted([k for k in ref.get("math", {}) if ref["math"].get(k) != parts.get(k)]
                                       + (["simulation"] if ref.get("simulation") != sim else []))
        except (OSError, ValueError):
            report["differs"] = None
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
