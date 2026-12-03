"""Drop each catalogue shape onto a plane from random orientations, cluster the
rest orientations (modulo symmetry and yaw about the plane normal) and write
inhandcell/catalog.json plus objects/<shape>.obj."""

import argparse
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco as mj
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from inhandcell import catalog, quat  # noqa: E402

DROPS = 200
TOL_RAD = 0.25


def drop_model(shape):
    root = ET.fromstring(
        '<mujoco><option timestep="0.002"/><worldbody>'
        '<geom name="floor" type="plane" size="1 1 0.1"/>'
        '<body name="object"><freejoint name="object_pose"/></body>'
        '</worldbody></mujoco>')
    body = root.find("./worldbody/body[@name='object']")
    for i, g in enumerate(catalog.geoms(shape)):
        attrs = {"name": f"o{i}", "friction": "0.75 0.001 0.0001",
                 "solref": "0.004 1", "condim": "6", "density": "800"}
        if "pos" in g:
            attrs["pos"] = " ".join(map(str, g["pos"]))
        if "quat" in g:
            attrs["quat"] = " ".join(map(str, g["quat"]))
        t = g["type"]
        if t == "box":
            attrs.update(type="box", size=" ".join(map(str, g["size"])))
        elif t == "cylinder":
            attrs.update(type="cylinder", size=" ".join(map(str, g["size"])))
        elif t == "capsule":
            attrs.update(type="capsule", size=str(g["radius"]),
                         fromto=" ".join(map(str, g["fromto"])))
        elif t == "prism":
            verts = [c for z in (-g["half_z"], g["half_z"])
                     for x, y in g["corners"] for c in (x, y, z)]
            ET.SubElement(root, "asset")
            ET.SubElement(root.find("asset"), "mesh", name="p",
                          vertex=" ".join(map(str, verts)))
            attrs.update(type="mesh", mesh="p")
        ET.SubElement(body, "geom", **attrs)
    return mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


def drop_quats(shape, drops, seed=11):
    model = drop_model(shape)
    data = mj.MjData(model)
    rng = np.random.default_rng(seed)
    pts = catalog.surface_points(shape)
    out = []
    for _ in range(drops):
        mj.mj_resetData(model, data)
        q = rng.normal(size=4)
        q /= np.linalg.norm(q)
        low = (pts @ quat.to_matrix(q).T)[:, 2].min()
        data.qpos[:3] = (0, 0, 0.015 - low)
        data.qpos[3:7] = q
        mj.mj_step(model, data, nstep=500)
        out.append(tuple(np.round(data.qpos[3:7] / np.linalg.norm(data.qpos[3:7]), 6)))
    return out


def canonical(rep, sym):
    """Normalize a rest quat's yaw: rotate about z until the object's local x
    axis points as close to +x as its symmetry allows (deterministic rep)."""
    best, best_key = rep, None
    for deg in np.linspace(0, 2 * np.pi, 200):
        q = quat.mul(quat.from_axis_angle([0, 0, 1], deg), np.asarray(rep))
        # Prefer reps whose local x has max world-x component, tie-break +y.
        x_world = quat.to_matrix(q) @ np.array([1.0, 0, 0])
        key = (round(float(x_world[0]), 6), round(float(x_world[1]), 6))
        if best_key is None or key > best_key:
            best_key, best = key, q
    return best


def cluster(final_quats, sym):
    reps, counts = [], []
    for q in final_quats:
        placed = False
        for i, rep in enumerate(reps):
            # Same class if a yaw about z makes them symmetry-equal.
            d = min(quat.sym_error(q, quat.mul(quat.from_axis_angle([0, 0, 1], a), rep), sym)
                    for a in np.linspace(0, 2 * np.pi, 36, endpoint=False))
            if d < TOL_RAD:
                counts[i] += 1
                placed = True
                break
        if not placed:
            reps.append(np.asarray(q, dtype=float))
            counts.append(1)
    total = sum(counts)
    order = np.argsort(counts)[::-1]
    return [{"quat": canonical(reps[i], sym).tolist(),
             "frequency": counts[i] / total} for i in order]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shape", choices=catalog.SHAPES)
    ap.add_argument("--drops", type=int, default=DROPS)
    ap.add_argument("--out", type=Path, default=catalog.CATALOG_PATH)
    ap.add_argument("--objects", type=Path,
                    default=Path(__file__).resolve().parent.parent
                    / "inhandcell" / "objects")
    args = ap.parse_args()
    shapes = [args.shape] if args.shape else list(catalog.SHAPES)
    data = json.loads(args.out.read_text()) if args.out.exists() else {"shapes": {}}
    for shape in shapes:
        rots, axis = catalog.find_symmetry(shape)
        sym = {"type": "axis", "axis": axis} if axis is not None else {
            "type": "finite", "quats": rots}
        finals = drop_quats(shape, args.drops)
        classes = cluster(finals, sym)
        data["shapes"][shape] = {
            "color": catalog.RGBA, "crush_load_n": 20.0,
            "dims": catalog.dims(shape), "geoms": catalog.geoms(shape),
            "symmetry": sym, "rest_classes": classes,
        }
        args.objects.mkdir(exist_ok=True)
        catalog.write_obj(shape, args.objects / f"{shape}.obj")
        print(json.dumps({"shape": shape, "symmetry": sym["type"],
                          "group_size": len(rots) if sym["type"] == "finite" else "axis",
                          "rest_classes": [(round(c["frequency"], 3)) for c in classes]}))
    args.out.write_text(json.dumps(data, indent=1) + "\n")


if __name__ == "__main__":
    main()
