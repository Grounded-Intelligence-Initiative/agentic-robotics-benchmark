import sys, numpy as np, simb as S, camref as CR
from PIL import Image
seed = int(sys.argv[1]); ts = [float(x) for x in sys.argv[2:]]
p = S.draw_client(np.random.default_rng(1000 + seed)); s = S.Sim(p, seed); r = CR.CamRef(s, seed)
g = r.plan(); orig = r.cams.cloud
def cl(*a, **k):
    P, L = orig(*a, **k)
    for t in ts:
        if abs(s.t - t) < 0.05: Image.fromarray(L).save(f"outb/seq_{seed}_{t}.png")
    return P, L
r.cams.cloud = cl
while s.t < max(ts) + 0.2:
    s.step(next(g))
