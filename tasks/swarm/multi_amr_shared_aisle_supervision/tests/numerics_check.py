"""Numerics fingerprint of the multi-AMR simulation and controller math libraries.

    /opt/venv/bin/python3 -I numerics_check.py
    /opt/venv/bin/python3 -I numerics_check.py --write numerics.json
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402

CONTROLLER_ENV = {
    "PATH": "/opt/venv/bin:/usr/local/bin:/usr/bin:/bin",
    "HOME": "/tmp",
    "LANG": "C.UTF-8",
}
MATH_TIMEOUT_S = 120.0
SEED = 20261201
STEPS = 120
SCALES = [1.0, 0.7, 0.4, 0.0]


def math_parts() -> dict:
    out = {}

    def put(name: str, *xs) -> None:
        h = hashlib.sha256()
        for x in xs:
            a = np.ascontiguousarray(x)
            h.update(str(a.dtype).encode())
            h.update(a.tobytes())
        out[name] = h.hexdigest()[:16]

    i = np.arange(1, 4097, dtype=np.int64)
    x = ((i * 2654435761) % 1000003).astype(np.float64) / 1000003.0
    y = ((i * 40503 + 977) % 999983).astype(np.float64) / 999983.0
    s = 6.0 * x - 3.0
    t = 6.0 * y - 3.0
    for dt in (np.float64, np.float32):
        a, b, u, v = s.astype(dt), t.astype(dt), x.astype(dt), y.astype(dt)
        tag = np.dtype(dt).name
        put("trig_" + tag, np.sin(a), np.cos(a), np.tan(a), np.arctan(a), np.arctan2(a, b))
        put("exp_" + tag, np.exp(a), np.log(u + dt(1e-3)), np.power(u + dt(0.1), b), np.sqrt(u), np.hypot(a, b))
        for n in (7, 64, 781, 4096):
            put("red_%s_%d" % (tag, n), a[:n].sum(), a[:n].mean(), np.dot(a[:n], b[:n]), np.linalg.norm(a[:n]), np.median(a[:n]))
    for n in (12, 64, 512):
        p = np.column_stack([s[:n], t[:n]]) * 0.06 + np.array([0.47, -0.13])
        A = np.column_stack([2 * p[:, 0], 2 * p[:, 1], np.ones(n)])
        bb = (p ** 2).sum(1)
        put("lin_%d" % n, np.linalg.lstsq(A, bb, rcond=None)[0], np.linalg.svd(A, compute_uv=False))
    M = np.outer(s[:350], t[:350]) + np.eye(350) * 5.0
    put("big", M @ M, np.linalg.solve(M[:200, :200] + np.eye(200) * 50.0, t[:200]))
    import scipy.linalg as sl  # noqa: E402
    import scipy.optimize as so  # noqa: E402

    put("scipy", sl.qr(M[:40, :40])[1], so.minimize(lambda z: float((z[0] - 0.3) ** 2 + (z[1] + 0.7) ** 2), np.zeros(2)).x)
    return out


if __name__ == "__main__" and sys.argv[1:] == ["--math"]:
    import warnings
    warnings.simplefilter("ignore")
    print(json.dumps(math_parts(), sort_keys=True))
    sys.exit(0)

import sim  # noqa: E402


def fingerprint() -> str:
    sp = sim.generate_shift(SEED, mode="nominal", canonical=True)
    h = hashlib.sha256()
    state = {"k": 0}

    def ctrl(obs):
        k = state["k"]
        s_val = SCALES[k % len(SCALES)]
        for r in obs["robots"]:
            h.update(np.asarray(r["odom"], dtype="<f8").tobytes())
            h.update(np.float64(r["v_meas"]).tobytes())
            h.update(r["depth_b64"].encode("ascii"))
            h.update(r["ir_b64"].encode("ascii"))
        state["k"] += 1
        return [s_val] * sim.NUM_ROBOTS

    res = sim.run_shift(sp, ctrl, render_cameras=True, steps=STEPS)
    h.update(json.dumps(res, sort_keys=True, default=str).encode())
    return h.hexdigest()


def controller_math() -> dict:
    proc = subprocess.run(
        [sys.executable, "-I", os.path.abspath(__file__), "--math"],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        timeout=MATH_TIMEOUT_S,
        env=dict(CONTROLLER_ENV),
        check=True,
    )
    return json.loads(proc.stdout.decode("utf-8", "replace").strip().splitlines()[-1])


def combine(simulation: str, parts: dict) -> str:
    h = hashlib.sha256()
    h.update(simulation.encode())
    h.update(json.dumps(parts, sort_keys=True).encode())
    return h.hexdigest()


def main() -> None:
    simulation, parts = fingerprint(), controller_math()
    report = {
        "fingerprint": combine(simulation, parts),
        "simulation": simulation,
        "math": parts,
        "steps": STEPS,
        "seed": SEED,
        "openblas_coretype": os.environ.get("OPENBLAS_CORETYPE"),
        "numpy": np.__version__,
    }
    here = os.path.join(os.path.dirname(os.path.abspath(__file__)), "numerics.json")
    if os.path.isfile(here):
        with open(here) as fh:
            ref = json.load(fh)
        report["differs"] = sorted(
            (["simulation"] if ref.get("simulation") != simulation else [])
            + [
                "math." + k
                for k in sorted(set(parts) | set(ref.get("math", {})))
                if ref.get("math", {}).get(k) != parts.get(k)
            ]
        )
    if len(sys.argv) == 3 and sys.argv[1] == "--write":
        with open(sys.argv[2], "w") as fh:
            json.dump(
                {
                    "fingerprint": report["fingerprint"],
                    "simulation": simulation,
                    "math": parts,
                    "steps": STEPS,
                    "seed": SEED,
                    "what": "sha256 of multi-AMR simulation trajectory + NumPy/SciPy math under controller whitelist env",
                },
                fh,
                indent=1,
                sort_keys=True,
            )
            fh.write("\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
