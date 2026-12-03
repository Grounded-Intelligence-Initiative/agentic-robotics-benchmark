import sys, os, json
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent.parent))
import numpy as np, mujoco as mj
from inhandcell import catalog, cell as cellmod, config, sampling
cfg = config.DEFAULT_CONFIG
out = {}
for shape in sorted(catalog_shapes := list(catalog.SHAPES)):
    pens = []
    for seed in (7000, 7040):
        ep = sampling.episode_from_seed(seed, cfg, forced_shape=shape)
        c = cellmod.Cell(ep, sampling.hand_nuisance(cfg["hand_seed"]), cfg,
                         leap_dir=os.environ["INHAND_LEAP_DIR"])
        c.reset()
        # after settle, measure min contact dist on object geoms over 30 ticks
        worst = 0.0
        import mujoco
        c.data.ctrl[:] = cfg["q_home"]
        for _ in range(300):
            mj.mj_step(c.model, c.data)
            d = c.data
            for i in range(d.ncon):
                con = d.contact[i]
                g1, g2 = con.geom1, con.geom2
                names = (mj.mj_id2name(c.model, mj.mjtObj.mjOBJ_GEOM, g1) or "",
                         mj.mj_id2name(c.model, mj.mjtObj.mjOBJ_GEOM, g2) or "")
                if any("object" in n for n in names):
                    worst = min(worst, con.dist)
        pens.append(round(-worst * 1000, 3))  # penetration mm (positive)
        c.close()
    out[shape] = max(pens)
print(json.dumps({"max_rest_penetration_mm": out}))
