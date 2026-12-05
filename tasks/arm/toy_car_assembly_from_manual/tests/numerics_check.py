"""Numerics fingerprint of the cell and of a controller's arithmetic (run by verify.py before anything is graded).

    /opt/venv/bin/python3 -I numerics_check.py        # prints one JSON line: {"fingerprint": sha256, ...}

The cell's operational-space controller (toycar_env.ToyCarEnv) solves small linear systems with NumPy every physics
step, and NumPy's OpenBLAS picks its kernels by CPU; a controller's own NumPy results differ in the last bit where
NumPy's AVX-512 loops are on. On another kernel or loop the closed loop runs another trajectory (review of PR #226:
one reference episode took 1812, 1813 or 1814 steps under emulated AVX2 and AVX-512 dispatch). The image's .pth pins
both for every /opt/venv Python (environment/Dockerfile). This check

  * runs STEPS control steps of one episode that is nobody's (SEED is neither a practice seed nor a graded one, which
    are 64-bit draws from the grader's entropy; no image and no manual drawn) under a fixed script of actions built
    from integers (moves, turns, tilts, the gripper), and hashes the joint state, the hand pose and the wrist wrench
    after every step (`simulation`);
  * hashes a set of NumPy and SciPy results computed by a Python started as the grader starts a controller's run.sh,
    with PATH, HOME and LANG only, so that the pins come from the image's .pth alone (`math`).

The fingerprint is the sha256 of both. verify.py compares it with tests/numerics.json and refuses to grade (a task
error) on a machine that does not reproduce it; the report names the part that differs. Images are not hashed: the
CPU renderer (llvmpipe) may differ by a few pixels between hosts.

    /opt/venv/bin/python3 -I numerics_check.py --write numerics.json     # a maintainer, after a change of the cell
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
MATH_TIMEOUT_S = 300.0
SEED = 20261201
STEPS = 200


def math_parts():
    """Hashes of NumPy and SciPy floating-point results on fixed data built from integers: the functions a
    controller's own arithmetic is made of (elementary functions in both float types, sums, linear algebra small and
    large, filters, fits). A part that differs between two machines names the library that computes differently.
    (pantry_jar_refilling's set, without OpenCV, which this image lacks.)"""
    out = {}
    def put(name, *xs):
        h = hashlib.sha256()
        for x in xs:
            a = np.ascontiguousarray(x)
            h.update(str(a.dtype).encode()); h.update(a.tobytes())
        out[name] = h.hexdigest()[:16]
    i = np.arange(1, 4097, dtype=np.int64)
    x = ((i * 2654435761) % 1000003).astype(np.float64) / 1000003.0          # (0, 1)
    y = ((i * 40503 + 977) % 999983).astype(np.float64) / 999983.0
    s = 6.0 * x - 3.0; t = 6.0 * y - 3.0
    for dt in (np.float64, np.float32):
        a, b, u, v = s.astype(dt), t.astype(dt), x.astype(dt), y.astype(dt)
        tag = np.dtype(dt).name
        put("trig_" + tag, np.sin(a), np.cos(a), np.tan(a), np.arctan(a), np.arctan2(a, b), np.arcsin(2 * u - 1), np.arccos(2 * v - 1))
        put("exp_" + tag, np.exp(a), np.expm1(a), np.log(u + dt(1e-3)), np.log1p(u), np.log2(u + dt(1e-3)), np.log10(u + dt(1e-3)), np.power(u + dt(0.1), b),
            np.tanh(a), np.sinh(a), np.cosh(a), np.cbrt(a), np.sqrt(u), np.hypot(a, b))
        for n in (7, 64, 781, 4096):
            put("red_%s_%d" % (tag, n), a[:n].sum(), a[:n].mean(), a[:n].std(), np.dot(a[:n], b[:n]), np.linalg.norm(a[:n]), np.cumsum(a[:n]), np.median(a[:n]))
    for n in (3, 40, 781, 2500):
        p = np.column_stack([s[:n], t[:n]]) * 0.06 + np.array([0.47, -0.13])
        A = np.column_stack([2 * p[:, 0], 2 * p[:, 1], np.ones(n)]); bb = (p ** 2).sum(1)
        mu = p.mean(0); C = np.cov((p - mu).T) if n > 3 else np.eye(2)
        K = np.array([[415.7, 0, 320.0], [0, 415.7, 240.0], [0, 0, 1.0]])
        d = np.linalg.solve(K, np.column_stack([p * 500, np.ones(n)]).T)
        put("lin_%d" % n, np.linalg.lstsq(A, bb, rcond=None)[0] if n > 3 else 0.0, d, K @ d, np.linalg.eigh(C)[0], np.abs(np.linalg.eigh(C)[1]),
            (p - mu) @ np.array([0.6, 0.8]), np.linalg.norm(p - mu, axis=1), np.linalg.svd(A, compute_uv=False), np.linalg.pinv(A[:50]) if n > 3 else 0.0)
    M = np.outer(s[:400], t[:400]) + np.eye(400) * 5
    put("big", M @ M, np.linalg.inv(M[:64, :64] + np.eye(64) * 50), np.linalg.solve(M[:300, :300] + np.eye(300) * 60, t[:300]), M.astype(np.float32) @ M.astype(np.float32))
    try:
        import scipy.linalg as sl, scipy.optimize as so, scipy.ndimage as nd
        p = np.column_stack([s[:781], t[:781]])
        A = np.column_stack([p, np.ones(781)])
        r = so.least_squares(lambda q: np.hypot(p[:, 0] - q[0], p[:, 1] - q[1]) - q[2], [0.1, 0.1, 1.0])
        put("scipy", sl.lstsq(A, s[781:1562])[0], sl.eigh(A.T @ A)[0], sl.svd(A, compute_uv=False), r.x, nd.gaussian_filter(M[:64, :64], 1.5), sl.expm(M[:6, :6] / 50))
    except ImportError:
        out["scipy"] = "absent"
    return out


if __name__ == "__main__" and sys.argv[1:] == ["--math"]:
    import warnings
    warnings.simplefilter("ignore")
    print(json.dumps(math_parts(), sort_keys=True))
    sys.exit(0)

import toycar_env as E  # noqa: E402


def script():
    """STEPS actions from integer arithmetic only: the hand goes down and sideways, turns and tilts, opens and closes."""
    out = []
    for i in range(STEPS):
        dx = ((i * 7) % 11 - 5) / 500.0
        dy = ((i * 5) % 13 - 6) / 600.0
        dz = -0.01 if i < 60 else ((i * 3) % 7 - 3) / 400.0
        dyaw = ((i * 3) % 9 - 4) / 40.0
        dtilt = ((i * 11) % 7 - 3) / 50.0 if 80 <= i < 160 else 0.0
        grip = -1.0 if i % 50 < 25 else 1.0
        out.append([dx, dy, dz, dyaw, dtilt, grip])
    return out


def fingerprint():
    env = E.ToyCarEnv(render=False, manual=False)
    obs = env.reset(SEED)
    h = hashlib.sha256()

    def put(o):
        for k in ("q", "ee_pos", "ee_quat", "wrench"):
            h.update(np.ascontiguousarray(o[k], dtype="<f8").tobytes())
        h.update(np.ascontiguousarray(env.data.qpos, dtype="<f8").tobytes())
        h.update(np.ascontiguousarray(env.data.qvel, dtype="<f8").tobytes())

    put(obs)
    for action in script():
        obs, done, _info = env.step(action)
        put(obs)
        if done:
            break
    if env.fault:
        raise RuntimeError("the numerics script made the cell fault: {}".format(env.fault))
    if not np.all(np.isfinite(env.data.qpos)):
        raise RuntimeError("the numerics script made the cell unstable")
    env.close()
    return h.hexdigest()


def controller_math():
    """math_parts() from a fresh interpreter with a controller's environment (the grader starts run.sh with these
    three variables and nothing else)."""
    proc = subprocess.run([sys.executable, "-I", os.path.abspath(__file__), "--math"], stdout=subprocess.PIPE,
                          stderr=subprocess.DEVNULL, timeout=MATH_TIMEOUT_S, env=dict(CONTROLLER_ENV), check=True)
    return json.loads(proc.stdout.decode("utf-8", "replace").strip().splitlines()[-1])


def combine(simulation, parts):
    h = hashlib.sha256()
    h.update(simulation.encode())
    h.update(json.dumps(parts, sort_keys=True).encode())
    return h.hexdigest()


def main():
    simulation, parts = fingerprint(), controller_math()
    report = {"fingerprint": combine(simulation, parts), "simulation": simulation, "math": parts, "steps": STEPS,
              "seed": SEED, "openblas_coretype": os.environ.get("OPENBLAS_CORETYPE"), "numpy": np.__version__}
    here = os.path.join(os.path.dirname(os.path.abspath(__file__)), "numerics.json")
    if os.path.isfile(here):
        with open(here) as fh:
            ref = json.load(fh)
        report["differs"] = sorted((["simulation"] if ref.get("simulation") != simulation else [])
                                   + ["math." + k for k in sorted(set(parts) | set(ref.get("math", {})))
                                      if ref.get("math", {}).get(k) != parts.get(k)])
    if len(sys.argv) == 3 and sys.argv[1] == "--write":
        with open(sys.argv[2], "w") as fh:
            json.dump({"fingerprint": report["fingerprint"], "simulation": simulation, "math": parts, "steps": STEPS,
                       "seed": SEED,
                       "what": "fingerprint: sha256 of `simulation` (the sha256 of the joint state, hand pose and "
                               "wrench after each of the script's control steps of the cell, under the image's pins: "
                               "OPENBLAS_CORETYPE=Haswell, OPENBLAS_L2_SIZE=256, one thread, NumPy without its AVX-512 "
                               "loops) and of `math` (hashes of NumPy and SciPy results from a Python started as a "
                               "controller is): tests/numerics_check.py"}, fh, indent=1, sort_keys=True)
            fh.write("\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
