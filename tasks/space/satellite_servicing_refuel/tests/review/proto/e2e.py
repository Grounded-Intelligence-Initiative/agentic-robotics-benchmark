"""Checkpoint C1c: camera-only capture (camref.CamRef: stereo tracker, window, wrist fit, look-alike guard, window
retries) + the non-privileged cap routine (capreader.ReaderRef: reads each cap's kind from the wrist roll angle and
its own torque, the heater's temperature). STILL PRIVILEGED in between (stated in the report): the detumble's stop
test, the berth, the flap peel force, the tool-change and mating poses (client pose after the grapple).
Usage: MUJOCO_GL=egl e2e.py N [first] [cfg json]"""
import json, sys, time
from multiprocessing import Pool
import numpy as np
import simb as S, camref as CR, capreader as RD


class E2E(CR.CamRef, RD.ReaderRef):
    pass


CFG = {"windows": 3, "close_ep": 0.016, "close_er": 7, "reseed": True}


def one(seed):
    p = S.draw_client(np.random.default_rng(1000 + seed))
    s = S.Sim(p, seed)
    r = E2E(s, seed, cfg=dict(CFG))
    r.noise = 0.0
    t0 = time.time()
    ok, why = r.run(t_max=4000.0)
    return dict(seed=seed, ok=ok, why=why, phase=r.phase, forms=(p["co"]["form"], p["ci"]["form"]),
                grappled=any(e[0] == "grappled" for e in s.events), t_sim=round(s.t), wall=round(time.time() - t0),
                frames=r.cams.frames, log=[str(x) for x in r.log if "read" in str(x) or "window" in str(x)
                                           or "reseed" in str(x)][:8])


if __name__ == "__main__":
    n = int(sys.argv[1]); first = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    if len(sys.argv) > 3:
        CFG.update(json.loads(sys.argv[3]))
    with Pool(min(int(CFG.get("workers", 4)), n)) as pool:
        res = pool.map(one, range(first, first + n))
    for r in res: print(json.dumps(r))
    print(f"SUMMARY e2e: {sum(r['ok'] for r in res)}/{len(res)} done; grappled {sum(r['grappled'] for r in res)}")
