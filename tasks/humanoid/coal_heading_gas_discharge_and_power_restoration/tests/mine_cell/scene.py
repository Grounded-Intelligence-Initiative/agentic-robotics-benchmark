"""Build the mine cell's MuJoCo model (cell internals): the district's roadways (the intake with the fan station and the
substation chamber, the crosscut with its two doors, the return roadway, the heading under recovery with its
distribution point niche and roof cavities), their support, the duct, the pipes and cables, the lamps, the equipment
(equip.py) and one G1 humanoid.

Geometry comes from site.py (the episode's survey). What the cameras see is drawn from the procedural meshes and
textures of meshes.py and textures.py (geom group 1, no contact); what the robot collides with are primitive colliders
(group 3, hidden). Collision bits (robot.py): 1 = the static roadways and fixtures, 2 = the robot, 4 = loose parts and
tools, 8 = floor, 16 = a held part; 32 = equipment (the robot collides with it, loose parts do not).
"""

from __future__ import annotations

import math

import mujoco
import numpy as np

from . import meshes as M
from . import site as S
from . import textures as T
from .look import add_view_options
from .robot import FLOOR, OBJ, ROBOT, WORLD, g1_spec

G = mujoco.mjtGeom
VIS = dict(contype=0, conaffinity=0, group=1, mass=0.0)            # drawn only: no contact, no mass
EQUIP = 32
COL = dict(contype=WORLD, conaffinity=ROBOT | OBJ, group=3, condim=3, friction=[0.6, 0.005, 0.0001])
COL_EQUIP = dict(contype=EQUIP, conaffinity=ROBOT, group=3, condim=3, friction=[0.6, 0.005, 0.0001])
ROLE = mujoco.mjtTextureRole

LED_RGB = {"green": (0.0, 1.0, 0.12), "amber": (1.0, 0.32, 0.0), "blue": (0.0, 0.22, 1.0), "white": (1.0, 1.0, 1.0),
           "red": (1.0, 0.02, 0.0)}
LED_EMISSION = 0.45
SHADOWS = False          # shadow maps cost ~0.16 s of CPU per light per frame; ambient occlusion grounds things
LAMP_CD = 320000.0       # an explosion-proof LED roadway lamp (DGS-type), the model's units (see look.py)
HEADLAMP_CD = 420000.0   # each of the robot's two headlamps
FLOOD_CD = 160000.0      # the robot's forward-up flood light
WRIST_CD = 25000.0       # each wrist camera's ring light
LAMP_RANGE = 22.0


def quat_z(yaw):
    return [math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]


def quat_axis(axis, ang):
    a = np.asarray(axis, float)
    a = a / np.linalg.norm(a)
    s = math.sin(ang / 2)
    return [math.cos(ang / 2), a[0] * s, a[1] * s, a[2] * s]


def rot_z(yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


# ------------------------------------------------------------------------------------------------ materials
class Bank:
    """Textures and materials of the model, made on demand (deduplicated by key)."""

    def __init__(self, spec):
        self.s = spec
        self.tex = {}
        self.mats = {}
        self.uv_scale = {}

    def _texture(self, key, img, srgb):
        if key not in self.tex:
            t = self.s.add_texture()
            t.name = "tx_%d" % len(self.tex)
            t.type = mujoco.mjtTexture.mjTEXTURE_2D
            img = np.ascontiguousarray(img[..., :3])
            t.width, t.height = int(img.shape[1]), int(img.shape[0])
            t.nchannel = 3
            t.colorspace = mujoco.mjtColorSpace.mjCOLORSPACE_SRGB if srgb else mujoco.mjtColorSpace.mjCOLORSPACE_LINEAR
            t.data = np.ascontiguousarray(img[::-1]).tobytes()
            self.tex[key] = t.name
        return self.tex[key]

    def _orm(self, rough, metal):
        key = ("orm", round(rough, 3), round(metal, 3))
        return self._texture(key, T.pack(1.0, rough, metal), False)

    def _new(self, key):
        mt = self.s.add_material()
        mt.name = "mt_%d" % len(self.mats)
        for role in range(int(ROLE.mjNTEXROLE)):
            mt.textures[role] = ""
        self.mats[key] = mt.name
        return mt

    def textured(self, setname, tint=(1.0, 1.0, 1.0), tile=None, alpha=1.0, emission=0.0):
        """A tileable set (textures.SETS) at `tile` metres per repeat (the mesh's texture coordinates are metres)."""
        tile = float(tile or T.SETS[setname][1])
        key = ("t", setname, tuple(round(c, 3) for c in tint), round(tile, 4), round(alpha, 3), round(emission, 3))
        if key in self.mats:
            return self.mats[key]
        st = T.texture_set(setname)
        mt = self._new(key)
        mt.textures[ROLE.mjTEXROLE_RGB] = self._texture(("set", setname, "albedo"), st["albedo"], True)
        mt.textures[ROLE.mjTEXROLE_NORMAL] = self._texture(("set", setname, "normal"), st["normal"], False)
        mt.textures[ROLE.mjTEXROLE_ORM] = self._texture(("set", setname, "orm"), st["orm"], False)
        mt.texuniform = False
        if alpha < 1.0:
            mt.texrepeat = [1.0, 1.0]
            self.uv_scale[mt.name] = 1.0 / tile
        else:
            mt.texrepeat = [1.0 / tile, 1.0 / tile]
        mt.rgba = [float(tint[0]), float(tint[1]), float(tint[2]), float(alpha)]
        mt.roughness, mt.metallic, mt.specular, mt.reflectance = 1.0, 1.0, 0.5, 0.0
        mt.emission = float(emission)
        return mt.name

    def plain(self, rgb, rough=0.6, metal=0.0, alpha=1.0, emission=0.0):
        key = ("p", tuple(round(c, 4) for c in rgb), round(rough, 3), round(metal, 3), round(alpha, 3), round(emission, 3))
        if key in self.mats:
            return self.mats[key]
        mt = self._new(key)
        mt.textures[ROLE.mjTEXROLE_ORM] = self._orm(rough, metal)
        mt.rgba = [float(rgb[0]), float(rgb[1]), float(rgb[2]), float(alpha)]
        mt.roughness, mt.metallic, mt.specular, mt.reflectance = 1.0, 1.0, 0.5, 0.0
        mt.emission = float(emission)
        return mt.name

    def image(self, key, img, rough=0.5, metal=0.0, emission=0.0, repeat=(1.0, 1.0)):
        """A single-use panel texture (a board, a nameplate, a display state) mapped by the mesh's own 0..1 coordinates."""
        mkey = ("i", key, round(rough, 3), round(metal, 3), round(emission, 3), tuple(repeat))
        if mkey in self.mats:
            return self.mats[mkey]
        mt = self._new(mkey)
        mt.textures[ROLE.mjTEXROLE_RGB] = self._texture(("img", key), img, True)
        mt.textures[ROLE.mjTEXROLE_ORM] = self._orm(rough, metal)
        mt.texuniform = False
        mt.texrepeat = [float(repeat[0]), float(repeat[1])]
        mt.rgba = [1.0, 1.0, 1.0, 1.0]
        mt.roughness, mt.metallic, mt.specular, mt.reflectance = 1.0, 1.0, 0.5, 0.0
        mt.emission = float(emission)
        return mt.name


# ------------------------------------------------------------------------------------------------ geometry helper
class Builder:
    def __init__(self, spec, bank):
        self.s, self.bank = spec, bank
        self.meshes = set()
        self.spec_meshes = set()
        self.mesh_data = {}
        self.n = 0
        self.switchable = {}     # name -> (geom name, {state: material}, initial state): the cell swaps materials
        self.static_frames = {}
        self.static_parts = {}
        self.merge_bodies = {}
        self.local_parts = {}

    def static_frame(self, body, pos, quat):
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, np.asarray(quat, float))
        self.static_frames[body.name] = (R.reshape(3, 3), np.asarray(pos, float))

    def flush_static(self):
        wb = self.s.worldbody
        for k, (mat, parts) in enumerate(sorted(self.static_parts.items())):
            for j in range(0, len(parts), 600):
                data = M.merge(*parts[j:j + 600])
                name = "static_%d_%d" % (k, j // 600)
                self.mesh(name, data)
                self.spec_mesh(name)
                wb.add_geom(name=name, type=G.mjGEOM_MESH, meshname=name, material=mat, **VIS)
        self.static_parts.clear()
        for k, ((bname, mat), parts) in enumerate(sorted(self.local_parts.items())):
            name = "local_%d" % k
            self.mesh(name, M.merge(*parts))
            self.spec_mesh(name)
            self.merge_bodies[bname].add_geom(name=name, type=G.mjGEOM_MESH, meshname=name, material=mat, **VIS)
        self.local_parts.clear()

    def mesh(self, name, data):
        if name not in self.meshes:
            self.mesh_data[name] = data
            self.meshes.add(name)
        return name

    def spec_mesh(self, name):
        if name not in self.spec_meshes:
            V, F, N, UV = self.mesh_data[name]
            m = self.s.add_mesh(name=name, inertia=mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL)
            m.uservert = np.asarray(V, np.float64).ravel()
            m.usernormal = np.asarray(N, np.float64).ravel()
            m.usertexcoord = np.asarray(UV, np.float64).ravel()
            m.userface = np.asarray(F, np.int32).ravel()
            self.spec_meshes.add(name)
        return name

    def vis(self, body, mesh_name, data, material, pos=(0, 0, 0), quat=(1, 0, 0, 0), name=None, rgba=None):
        """A drawn-only mesh geom (group 1). `data` may be None when the mesh is already registered. A static body's
        unnamed geoms are merged per material into world meshes."""
        if data is not None:
            sc = self.bank.uv_scale.get(material)
            if sc is not None:
                V, F, N, UV = data
                data = (V, F, N, UV * sc)
            self.mesh(mesh_name, data)
        if body.name in self.merge_bodies and rgba is None and name is None:
            Rg = np.zeros(9)
            mujoco.mju_quat2Mat(Rg, np.asarray(quat, float))
            V, F, N, UV = self.mesh_data[mesh_name]
            self.local_parts.setdefault((body.name, material), []).append(M.transform((V, F, N, UV), R=Rg.reshape(3, 3), t=pos))
            return None
        if body.name in self.static_frames and rgba is None and name is None:
            Rb, tb = self.static_frames[body.name]
            Rg = np.zeros(9)
            mujoco.mju_quat2Mat(Rg, np.asarray(quat, float))
            Rg = Rg.reshape(3, 3)
            V, F, N, UV = self.mesh_data[mesh_name]
            self.static_parts.setdefault(material, []).append(M.transform((V, F, N, UV), R=Rb @ Rg, t=Rb @ np.asarray(pos, float) + tb))
            return None
        self.n += 1
        kw = dict(VIS)
        if rgba is not None:
            kw["rgba"] = list(rgba)
        self.spec_mesh(mesh_name)
        return body.add_geom(name=name or "v%d" % self.n, type=G.mjGEOM_MESH, meshname=mesh_name, material=material,
                             pos=[float(v) for v in pos], quat=[float(v) for v in quat], **kw)

    def prim(self, body, gtype, size, pos, material, quat=(1, 0, 0, 0), name=None, rgba=None):
        self.n += 1
        kw = dict(VIS)
        if rgba is not None:
            kw["rgba"] = list(rgba)
        return body.add_geom(name=name or "p%d" % self.n, type=gtype, size=[float(v) for v in size],
                             pos=[float(v) for v in pos], quat=[float(v) for v in quat], material=material, **kw)

    def col(self, body, half, pos, quat=(1, 0, 0, 0), name=None, kind=None, mass=None):
        """A box collider (group 3, hidden). kind: None = the roadways (robot and parts collide), "equip" = equipment
        (only the robot collides), or a dict of contact attributes."""
        self.n += 1
        kw = dict(COL if kind is None else COL_EQUIP if kind == "equip" else kind)
        if mass is not None:
            kw["mass"] = float(mass)
        else:
            kw.setdefault("mass", 0.0)
        return body.add_geom(name=name or "c%d" % self.n, type=G.mjGEOM_BOX, size=[float(v) for v in half],
                             pos=[float(v) for v in pos], quat=[float(v) for v in quat], **kw)

    def switch_geom(self, body, name, mesh_name, data, states, initial, pos=(0, 0, 0), quat=(1, 0, 0, 0)):
        """A geom whose material the cell swaps (a display's state, a lamp's diffuser, an indicator): `states` maps
        each state to a material."""
        g = self.vis(body, mesh_name, data, states[initial], pos=pos, quat=quat, name="sw_" + name)
        self.switchable[name] = (g.name, dict(states), initial)
        return g

    def lit_material(self, rgb, emission=LED_EMISSION):
        return self.bank.plain(rgb, 0.3, emission=emission)

    def box_aabb(self, body, name, lo, hi, material, collide=True, kind=None):
        """A box from its corner coordinates (world frame of `body`), drawn and (optionally) solid."""
        lo, hi = np.asarray(lo, float), np.asarray(hi, float)
        half, c = (hi - lo) / 2.0, (hi + lo) / 2.0
        if np.any(half <= 0):
            return
        self.vis(body, "%s_%d" % (name, self.n), M.box(tuple(half)), material, pos=tuple(c))
        self.n += 1
        if collide:
            self.col(body, tuple(half), tuple(c), kind=kind)


# ------------------------------------------------------------------------------------------------ the roadways
WALL_T = 0.30


def _segments(a0, a1, holes):
    """[a0, a1] minus the sorted open intervals `holes`."""
    out, cur = [], a0
    for h0, h1 in sorted(holes):
        if h1 <= cur or h0 >= a1:
            continue
        if h0 > cur:
            out.append((cur, h0))
        cur = max(cur, h1)
    if cur < a1:
        out.append((cur, a1))
    return out


def add_roadways(B, site, meta):
    s, bank, wb = B.s, B.bank, B.s.worldbody
    L = site["length"]
    shot = bank.textured("shotcrete")
    wash = bank.textured("whitewash")
    coal_rib, coal_roof = bank.textured("coal_rib"), bank.textured("coal_roof")
    floor_c = bank.textured("floor_coal")
    floor_d = bank.textured("floor_coal", tint=(1.25, 1.22, 1.18))
    face = bank.textured("coal_face")
    t = WALL_T
    wb.add_geom(name="floor_col", type=G.mjGEOM_PLANE, size=[400, 400, 0.1], pos=[0, 0, 0], contype=FLOOR,
                conaffinity=OBJ, group=3)
    # ---- the intake (auxiliary haulage) roadway: shotcrete, its lower ribs whitewashed, concrete-and-coal floor
    xw, xe = S.X_INTAKE_W, S.X_INTAKE_E
    y0, y1 = S.INTAKE_Y
    H = S.INTAKE_H
    sub = S.substation(site)["chamber"]
    B.box_aabb(wb, "in_floor", (xw, y0, -0.05), (xe, y1, 0.0), floor_d, collide=False)
    for ya, yb in _segments(y0, y1, [(-S.CROSSCUT_W / 2, S.CROSSCUT_W / 2)]):                 # east rib
        B.box_aabb(wb, "in_rib_e", (xe, ya, 0), (xe + t, yb, H), shot)
        B.box_aabb(wb, "in_wash_e", (xe - 0.004, ya, 0), (xe, yb, 1.2), wash, collide=False)
    for ya, yb in _segments(y0, y1, [(sub["y0"] + 2.6, sub["y1"] - 2.6)]):                       # west rib
        B.box_aabb(wb, "in_rib_w", (xw - t, ya, 0), (xw, yb, H), shot)
        B.box_aabb(wb, "in_wash_w", (xw, ya, 0), (xw + 0.004, yb, 1.2), wash, collide=False)
    B.box_aabb(wb, "in_roof", (xw - t, y0, H), (xe + t, y1, H + t), shot)
    B.box_aabb(wb, "in_end_s", (xw - t, y0 - t, 0), (xe + t, y0, H), shot)
    B.box_aabb(wb, "in_end_n", (xw - t, y1, 0), (xe + t, y1 + t, H), shot)
    # rails of the auxiliary haulage (a 900 mm track near the west rib; the walkway is east of it)
    rail = bank.textured("rust_steel")
    for xr in (xw + 0.85, xw + 1.75):
        B.vis(wb, "rail_%g" % xr, M.box((0.035, (y1 - y0) / 2, 0.06)), rail, pos=(xr, (y0 + y1) / 2, 0.06))
    sleeper = bank.textured("timber", tint=(0.6, 0.6, 0.6))
    if "sleeper" not in B.meshes:
        B.mesh("sleeper", M.box((0.75, 0.10, 0.05)))
    for y in np.arange(y0 + 0.4, y1, 0.7):
        B.vis(wb, "sleeper", None, sleeper, pos=(xw + 1.30, float(y), 0.025))
    # ---- the substation chamber off the west rib
    cx0, cx1, cy0, cy1, ch = sub["x0"], sub["x1"], sub["y0"], sub["y1"], sub["h"]
    B.box_aabb(wb, "sub_floor", (cx0, cy0, -0.05), (cx1, cy1, 0.0), bank.textured("shotcrete", tint=(1.2, 1.2, 1.2)), collide=False)
    B.box_aabb(wb, "sub_w", (cx0 - t, cy0, 0), (cx0, cy1, ch), wash)
    B.box_aabb(wb, "sub_s", (cx0 - t, cy0 - t, 0), (cx1, cy0, ch), wash)
    B.box_aabb(wb, "sub_n", (cx0 - t, cy1, 0), (cx1, cy1 + t, ch), wash)
    B.box_aabb(wb, "sub_roof", (cx0 - t, cy0 - t, ch), (cx1, cy1 + t, ch + t), shot)
    for ya, yb in ((cy0, cy0 + 2.6), (cy1 - 2.6, cy1)):                                    # the doorway's jambs
        B.box_aabb(wb, "sub_jamb", (xw - t, ya, 0), (xw, yb, H), wash)
    B.box_aabb(wb, "sub_lintel", (xw - t, cy0 + 2.6, 2.6), (xw, cy1 - 2.6, H), wash)
    # ---- the crosscut (its two door walls are equip.add_doors)
    ccy0, ccy1 = -S.CROSSCUT_W / 2, S.CROSSCUT_W / 2
    Hc = S.CROSSCUT_H
    B.box_aabb(wb, "cc_floor", (xe, ccy0, -0.05), (S.X_RETURN_W, ccy1, 0.0), floor_d, collide=False)
    B.box_aabb(wb, "cc_s", (xe, ccy0 - t, 0), (S.X_RETURN_W, ccy0, Hc), shot)
    B.box_aabb(wb, "cc_n", (xe, ccy1, 0), (S.X_RETURN_W, ccy1 + t, Hc), shot)
    B.box_aabb(wb, "cc_roof", (xe, ccy0 - t, Hc), (S.X_RETURN_W, ccy1 + t, Hc + t), shot)
    B.box_aabb(wb, "cc_head_w", (xe - 0.001, ccy0, Hc), (xe + t, ccy1, H), shot, collide=False)
    # ---- the return roadway
    rw, re_ = S.X_RETURN_W, S.X_RETURN_E
    ry0, ry1 = S.RETURN_Y
    Hr = S.RETURN_H
    B.box_aabb(wb, "re_floor", (rw, ry0, -0.05), (re_, ry1, 0.0), floor_d, collide=False)
    for ya, yb in _segments(ry0, ry1, [(ccy0, ccy1)]):
        B.box_aabb(wb, "re_rib_w", (rw - t, ya, 0), (rw, yb, Hr), shot)
    for ya, yb in _segments(ry0, ry1, [(-S.HEADING_W / 2, S.HEADING_W / 2)]):
        B.box_aabb(wb, "re_rib_e", (re_, ya, 0), (re_ + t, yb, Hr), shot)
    B.box_aabb(wb, "re_roof", (rw - t, ry0, Hr), (re_ + t, ry1, Hr + t), shot)
    B.box_aabb(wb, "re_end_s", (rw - t, ry0 - t, 0), (re_ + t, ry0, Hr), shot)
    B.box_aabb(wb, "re_end_n", (rw - t, ry1, 0), (re_ + t, ry1 + t, Hr), shot)
    B.box_aabb(wb, "re_head", (re_, -S.HEADING_W / 2, Hr), (re_ + t, S.HEADING_W / 2, S.HEADING_H + t), shot, collide=False)
    # ---- the heading: coal ribs and roof (mesh pressed on), the niche, the cavities, the face
    hw, Hh = S.HEADING_W / 2, S.HEADING_H
    B.box_aabb(wb, "he_floor", (0.0, -hw, -0.05), (L, hw, 0.0), floor_c, collide=False)
    niche = (site["x_pd"], site["x_pd"] + S.NICHE_LEN)
    for xa, xb in _segments(0.0, L, [niche]):
        B.box_aabb(wb, "he_rib_n", (xa, hw, 0), (xb, hw + t, Hh), coal_rib)
    B.box_aabb(wb, "he_rib_s", (0.0, -hw - t, 0), (L, -hw, Hh), coal_rib)
    nd, nh = S.NICHE_DEPTH, 2.9
    B.box_aabb(wb, "ni_floor", (niche[0], hw, -0.05), (niche[1], hw + nd, 0.0), floor_d, collide=False)
    B.box_aabb(wb, "ni_back", (niche[0], hw + nd, 0), (niche[1], hw + nd + t, nh), shot)
    B.box_aabb(wb, "ni_w", (niche[0] - t, hw, 0), (niche[0], hw + nd + t, nh), shot)
    B.box_aabb(wb, "ni_e", (niche[1], hw, 0), (niche[1] + t, hw + nd + t, nh), shot)
    B.box_aabb(wb, "ni_roof", (niche[0] - t, hw, nh), (niche[1] + t, hw + nd + t, nh + t), shot)
    B.box_aabb(wb, "ni_lintel", (niche[0], hw, nh), (niche[1], hw + t, Hh), coal_rib, collide=False)
    # the roof with holes at the cavities
    holes = [(c["x"] - c["length"] / 2, c["x"] + c["length"] / 2) for c in site["cavities"]]
    for xa, xb in _segments(0.0, L, holes):
        B.box_aabb(wb, "he_roof", (xa, -hw - t, Hh), (xb, hw + t, Hh + t), coal_roof)
    for c in site["cavities"]:
        xa, xb = c["x"] - c["length"] / 2, c["x"] + c["length"] / 2
        ya, yb = c["y"] - c["width"] / 2, c["y"] + c["width"] / 2
        B.box_aabb(wb, "cv_roof_s", (xa, -hw - t, Hh), (xb, ya, Hh + t), coal_roof)
        B.box_aabb(wb, "cv_roof_n", (xa, yb, Hh), (xb, hw + t, Hh + t), coal_roof)
        add_cavity(B, c)
    B.box_aabb(wb, "he_face", (L, -hw - t, 0), (L + t, hw + t, Hh + t), face)
    meta["roadways"] = {"intake": {"x": (xw, xe), "y": (y0, y1), "h": H}, "crosscut": {"x": (xe, rw), "y": (ccy0, ccy1), "h": Hc},
                        "return": {"x": (rw, re_), "y": (ry0, ry1), "h": Hr}, "heading": {"x": (0.0, L), "y": (-hw, hw), "h": Hh},
                        "niche": {"x": niche, "y": (hw, hw + nd), "h": nh},
                        "substation": {"x": (cx0, cx1), "y": (cy0, cy1), "h": ch}}


def _dome(length, width, height, seed, n=14):
    """An irregular cavity above a rectangular roof opening: a lumpy dome mesh seen from below (normals inward)."""
    rng = np.random.default_rng(seed)
    us = np.linspace(-1.0, 1.0, n + 1)
    V, UV, idx = [], [], {}
    bumps = rng.normal(0.0, 0.10, (n + 1, n + 1))
    for i, u in enumerate(us):
        for j, v in enumerate(us):
            r = max(abs(u), abs(v))
            z = height * (1.0 - r ** 2.2) * (1.0 + bumps[i, j]) if r < 1.0 else 0.0
            x = u * length / 2 * (1.0 + 0.05 * bumps[j, i])
            y = v * width / 2 * (1.0 + 0.05 * bumps[i, j])
            idx[(i, j)] = len(V)
            V.append((x, y, max(0.0, z)))
            UV.append((x, y + z))
    F = []
    for i in range(n):
        for j in range(n):
            a, b, c, d = idx[(i, j)], idx[(i + 1, j)], idx[(i + 1, j + 1)], idx[(i, j + 1)]
            F += [(a, c, b), (a, d, c)]
    V = np.array(V, float)
    F = np.array(F, np.int32)
    N = np.zeros_like(V)
    for f in F:
        nn = np.cross(V[f[1]] - V[f[0]], V[f[2]] - V[f[0]])
        N[f] += nn
    N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-9)
    return V, F, N, np.array(UV, float)


def add_cavity(B, c):
    """A roof fall: the void above the roof line, its torn mesh hanging, two timber cribs built up into it."""
    bank, wb = B.bank, B.s.worldbody
    Hh = S.HEADING_H
    seed = int(c["x"] * 100) & 0xFFFF
    B.vis(wb, "cav_" + c["id"], _dome(c["length"], c["width"], c["height"], seed), bank.textured("coal_face", tint=(0.8, 0.8, 0.8)),
          pos=(c["x"], c["y"], Hh))
    galv = bank.textured("galv", tint=(0.7, 0.7, 0.7))
    rng = np.random.default_rng(seed + 1)
    for k in range(5):                                   # torn mesh flaps and a broken strap end hanging into the roadway
        x = c["x"] + rng.uniform(-0.45, 0.45) * c["length"]
        y = c["y"] + rng.choice([-1, 1]) * c["width"] / 2 * rng.uniform(0.7, 1.0)
        drop = rng.uniform(0.15, 0.45)
        flap = M.transform(M.box((rng.uniform(0.15, 0.4), 0.004, drop / 2)), R=rot_z(rng.uniform(-0.5, 0.5)))
        B.vis(wb, "flap_%s_%d" % (c["id"], k), flap, galv, pos=(x, y, Hh - drop / 2))
    timber = bank.textured("timber")
    if "crib_log" not in B.meshes:
        B.mesh("crib_log", M.box((0.07, 0.6, 0.07)))
    for sgn in (-1, 1):                                  # cribs at the opening's two ends, up into the void
        xc = c["x"] + sgn * (c["length"] / 2 - 0.45)
        for lvl in range(int(min(c["height"], 1.6) / 0.14)):
            z = Hh + 0.07 + lvl * 0.14
            if lvl % 2 == 0:
                for dx in (-0.25, 0.25):
                    B.vis(wb, "crib_log", None, timber, pos=(xc + dx, c["y"], z))
            else:
                for dy in (-0.25, 0.25):
                    B.vis(wb, "crib_log", None, timber, pos=(xc, c["y"] + dy, z), quat=quat_z(math.pi / 2))


# ------------------------------------------------------------------------------------------------ support
def add_support(B, site):
    """The heading's bolting: W steel straps across the roof every 0.9 m with 6 bolts each (plates and nuts), cable
    bolts (two per row, every second row) with their large plates and locks, rib bolts (4 per side and row)."""
    bank, wb = B.bank, B.s.worldbody
    L = site["length"]
    hw, Hh = S.HEADING_W / 2, S.HEADING_H
    galv = bank.textured("galv")
    dark = bank.textured("rust_steel")
    if "wstrap" not in B.meshes:
        B.mesh("wstrap", M.merge(M.box((0.13, hw - 0.25, 0.003)),
                                 M.transform(M.box((0.008, hw - 0.25, 0.012)), t=(0.11, 0, -0.008)),
                                 M.transform(M.box((0.008, hw - 0.25, 0.012)), t=(-0.11, 0, -0.008))))
        B.mesh("plate", M.box((0.075, 0.075, 0.005)))
        B.mesh("nut", M.lathe([(0.0, 0.0), (0.024, 0.0), (0.024, -0.030), (0.0, -0.030)], 6, cap_bottom=True))
        B.mesh("cplate", M.box((0.15, 0.15, 0.007)))
        B.mesh("clock", M.merge(M.lathe([(0.0, 0.0), (0.032, 0.0), (0.032, -0.07), (0.0, -0.07)], 10, cap_bottom=True),
                                M.lathe([(0.0, -0.07), (0.009, -0.07), (0.009, -0.22), (0.0, -0.22)], 6, cap_bottom=True)))
        B.mesh("rplate", M.box((0.005, 0.075, 0.075)))
        B.mesh("rnut", M.transform(M.lathe([(0.0, 0.0), (0.022, 0.0), (0.022, -0.026), (0.0, -0.026)], 6, cap_bottom=True),
                                   R=np.array([[0, 0, 1.0], [0, 1.0, 0], [-1.0, 0, 0]])))
    holes = [(c["x"] - c["length"] / 2 - 0.2, c["x"] + c["length"] / 2 + 0.2) for c in site["cavities"]]
    niche = (site["x_pd"] - 0.2, site["x_pd"] + S.NICHE_LEN + 0.2)
    rows = np.arange(0.45, L - 0.6, S.BOLT_ROW)
    ys = np.linspace(-hw + 0.4, hw - 0.4, S.ROOF_BOLTS_PER_ROW)
    for k, x in enumerate(rows):
        x = float(x)
        if any(a <= x <= b for a, b in holes):
            continue
        B.vis(wb, "wstrap", None, galv, pos=(x, 0.0, Hh - 0.004))
        for y in ys:
            B.vis(wb, "plate", None, galv, pos=(x, float(y), Hh - 0.012))
            B.vis(wb, "nut", None, dark, pos=(x, float(y), Hh - 0.017))
        if k % 2 == 1:
            for y in (-0.85, 0.85):
                B.vis(wb, "cplate", None, galv, pos=(x + 0.3, y, Hh - 0.008))
                B.vis(wb, "clock", None, dark, pos=(x + 0.3, y, Hh - 0.015))
        for zb in (0.75, 1.45, 2.15, 2.8):
            B.vis(wb, "rplate", None, galv, pos=(x, -hw + 0.006, zb))
            B.vis(wb, "rnut", None, dark, pos=(x, -hw + 0.011, zb), quat=quat_z(math.pi))
            if not (niche[0] <= x <= niche[1]):
                B.vis(wb, "rplate", None, galv, pos=(x, hw - 0.006, zb))
                B.vis(wb, "rnut", None, dark, pos=(x, hw - 0.011, zb))


# ------------------------------------------------------------------------------------------------ duct, pipes, cables
def duct_path(site):
    """The duct's axis from the quick coupling at the fan station to its outlet 4.5 m from the face (world points)."""
    fs = S.fan_station(site)
    c = fs["coupling"]
    L = site["length"]
    xa = S.X_INTAKE_E - 0.62
    z_in, z_cc = S.DUCT_Z, 2.50
    y_cc = S.CROSSCUT_W / 2 - 0.55
    pts = [(c["x"], c["y"] + 0.15, c["z"]), (c["x"], c["y"] + 1.2, c["z"] + 0.2), (xa, c["y"] + 3.0, z_in),
           (xa, y_cc - 2.0, z_in), (xa + 1.0, y_cc, z_cc), (S.X_INTAKE_E + 2.0, y_cc, z_cc), (S.X_RETURN_E - 0.5, y_cc, z_cc),
           (1.5, S.DUCT_Y_HEADING, S.DUCT_Z), (L - S.DUCT_OUTLET_FROM_FACE, S.DUCT_Y_HEADING, S.DUCT_Z)]
    return pts


def add_duct(B, site, meta):
    """The flexible duct (dia. 800 mm, yellow, anti-static and flame-retardant) on its messenger wire, with its joint rings every
    10 m and the rigid sections through the two door walls."""
    bank, wb = B.bank, B.s.worldbody
    pts = duct_path(site)
    fab = bank.textured("duct_yellow")
    r = S.DUCT_D / 2
    path = M.catmull_rom(pts, samples=6)
    # the first metre after the coupling belongs to the coupling's body (equip.py); the rest is static
    seg = [p for p in path if np.linalg.norm(np.asarray(p) - np.asarray(pts[0])) > 0.6]
    B.vis(wb, "duct", M.tube(seg, r, 20, cap=False), fab)
    galv = bank.textured("galv")
    wire = bank.plain((0.25, 0.25, 0.24), 0.5, 0.6)
    P = np.asarray(seg)
    dl = np.linalg.norm(np.diff(P, axis=0), axis=1)
    s_cum = np.concatenate([[0.0], np.cumsum(dl)])
    for s_ in np.arange(8.0, s_cum[-1] - 2.0, 10.0):               # joint rings
        i = int(np.searchsorted(s_cum, s_) - 1)
        i = max(0, min(i, len(P) - 2))
        a, b = P[i], P[i + 1]
        f = (s_ - s_cum[i]) / max(dl[i], 1e-6)
        p = a + f * (b - a)
        ax = (b - a) / max(dl[i], 1e-6)
        ring = M.tube([p - 0.03 * ax, p + 0.03 * ax], r + 0.012, 20, cap=False)
        B.vis(wb, "dring_%d" % int(s_), ring, galv)
    # messenger wire and hooks along the heading run
    L = site["length"]
    y, z = S.DUCT_Y_HEADING, S.DUCT_Z + r + 0.06
    B.vis(wb, "messenger", M.tube([(1.5, y, z), (L - 4.0, y, z)], 0.004, 6, cap=False), wire)
    if "dhook" not in B.meshes:
        B.mesh("dhook", M.tube([(0, 0, 0.0), (0, 0, -0.07)], 0.004, 5, cap=False))
    for x in np.arange(2.0, L - 4.0, 1.5):
        B.vis(wb, "dhook", None, wire, pos=(float(x), y, z))
    meta["duct"] = {"path": [list(map(float, p)) for p in pts], "outlet": list(map(float, pts[-1]))}


def add_pipes_and_cables(B, site, meta):
    """The heading's compressed-air main (yellow, dia. 108 mm) and water main (green, dia. 57 mm) on brackets along the north rib,
    the outlets of the air main every 50 m (a tee, a ball valve, a quick-coupler nipple), and three cables on hooks
    above them (>= 0.3 m above the pipes)."""
    bank, wb = B.bank, B.s.worldbody
    L = site["length"]
    hw = S.HEADING_W / 2
    yp = hw - S.PIPE_RIB_OFFSET
    yellow = bank.textured("paint_yellow")
    green = bank.textured("paint_blue", tint=(0.4, 1.6, 0.6))
    niche = (site["x_pd"] - 0.3, site["x_pd"] + S.NICHE_LEN + 0.3)
    spans = _segments(0.5, L - 2.0, [niche])
    for xa, xb in spans:
        B.vis(wb, "pipe_air_%g" % xa, M.tube([(xa, yp, S.PIPE_AIR_Z), (xb, yp, S.PIPE_AIR_Z)], 0.054, 12, cap=False), yellow)
        B.vis(wb, "pipe_wat_%g" % xa, M.tube([(xa, yp - 0.02, S.PIPE_WATER_Z), (xb, yp - 0.02, S.PIPE_WATER_Z)], 0.029, 10, cap=False), green)
    # around the niche the mains run along its back wall
    nb = hw + S.NICHE_DEPTH - 0.15
    for z, rr, mat, dy in ((S.PIPE_AIR_Z, 0.054, yellow, 0.0), (S.PIPE_WATER_Z, 0.029, green, -0.02)):
        p = [(niche[0], yp + dy, z), (niche[0] + 0.25, nb + dy, z), (niche[1] - 0.25, nb + dy, z), (niche[1], yp + dy, z)]
        B.vis(wb, "pipe_niche_%g" % z, M.tube(p, rr, 10, cap=False), mat)
    galv = bank.textured("galv")
    if "pbracket" not in B.meshes:
        B.mesh("pbracket", M.box((0.02, 0.10, 0.25)))
    for x in np.arange(1.0, L - 2.0, 3.0):
        if not (niche[0] <= x <= niche[1]):
            B.vis(wb, "pbracket", None, galv, pos=(float(x), hw - 0.10, (S.PIPE_AIR_Z + S.PIPE_WATER_Z) / 2))
    # cables on hooks (sagging between hooks)
    rubber = bank.textured("rubber")
    for k, (zc, rc) in enumerate(zip(S.CABLE_Z, (0.024, 0.020, 0.016))):
        for xa, xb in spans:
            pts = []
            for x in np.arange(xa, xb + 1e-6, 3.0):
                pts.append((float(x), hw - 0.07 - 0.03 * k, zc))
                if x + 1.5 < xb:
                    pts.append((float(x) + 1.5, hw - 0.07 - 0.03 * k, zc - 0.05))
            if len(pts) >= 2:
                B.vis(wb, "cable_%d_%g" % (k, xa), M.cable(pts, rc, samples=3, segments=8), rubber)
    if "chook" not in B.meshes:
        B.mesh("chook", M.box((0.006, 0.07, 0.006)))
    for x in np.arange(0.5, L - 2.0, 3.0):
        for zc in S.CABLE_Z:
            if not (niche[0] <= x <= niche[1]):
                B.vis(wb, "chook", None, galv, pos=(float(x), hw - 0.06, zc + 0.03))
    meta["air_outlets"] = []


# ------------------------------------------------------------------------------------------------ lamps
def add_lamp(B, meta, name, pos, circuit, direction=(0.0, 0.0, -1.0), cd=LAMP_CD, cutoff=70.0, on=True):
    """An explosion-proof LED lamp (housing, glass, cage) with its spot light. circuit: the switch whose supply lights it
    (None = a circuit the recovery never cuts)."""
    bank, wb = B.bank, B.s.worldbody
    if "lamp_body" not in B.meshes:
        B.mesh("lamp_body", M.merge(M.lathe([(0.0, 0.10), (0.075, 0.10), (0.075, -0.02), (0.06, -0.06), (0.0, -0.06)], 16,
                                            cap_bottom=True, cap_top=True),
                                    M.transform(M.box((0.012, 0.012, 0.05)), t=(0.0, 0.0, 0.14))))
        B.mesh("lamp_glass", M.lathe([(0.0, -0.06), (0.058, -0.06), (0.05, -0.10), (0.0, -0.11)], 16, cap_bottom=True))
    B.vis(wb, "lamp_body", None, bank.textured("paint_grey"), pos=pos)
    off = bank.plain((0.55, 0.55, 0.52), 0.15, alpha=1.0)
    lit = bank.plain((1.0, 0.97, 0.90), 0.15, emission=1.0)
    B.switch_geom(wb, "lamp_" + name, "lamp_glass", None, {"on": lit, "off": off}, "on" if on else "off", pos=pos)
    lt = wb.add_light(name="lamp_" + name, type=mujoco.mjtLightType.mjLIGHT_SPOT, pos=[pos[0], pos[1], pos[2] - 0.12],
                      dir=list(direction))
    lt.cutoff, lt.intensity, lt.range, lt.castshadow, lt.bulbradius = cutoff, cd, LAMP_RANGE, SHADOWS, 0.08
    lt.active = bool(on)
    meta["lamps"][name] = {"circuit": circuit, "pos": list(pos), "light": "lamp_" + name, "glass": "lamp_" + name}


def add_lamps(B, site, meta):
    """Fixed lighting where the mine has it: the intake roadway every 30 m and at the fan station, the substation, both
    sides of the doors, the return roadway's junction and pump (on R2), the heading's distribution point and belt drive
    (on its lighting unit ZBZ_LIGHT; off while the heading's power is off)."""
    meta["lamps"] = {}
    xi = (S.X_INTAKE_W + S.X_INTAKE_E) / 2 + 0.4
    for k, y in enumerate(np.arange(S.INTAKE_Y[0] + 10.0, S.INTAKE_Y[1] - 5.0, S.LAMP_SPACING_INTAKE)):
        add_lamp(B, meta, "in%d" % k, (xi, float(y), S.INTAKE_H - 0.18), None)
    fs = S.fan_station(site)
    add_lamp(B, meta, "fan", (S.X_INTAKE_E - 1.9, fs["fan_main"]["y"] - 1.0, S.INTAKE_H - 0.18), None)
    sub = S.substation(site)["chamber"]
    add_lamp(B, meta, "sub", ((sub["x0"] + sub["x1"]) / 2, (sub["y0"] + sub["y1"]) / 2, sub["h"] - 0.18), None)
    for k, x in enumerate((S.DOOR_X[0] - 2.5, (S.DOOR_X[0] + S.DOOR_X[1]) / 2, S.DOOR_X[1] + 2.5)):
        add_lamp(B, meta, "cc%d" % k, (x, 0.0, S.CROSSCUT_H - 0.18), None)
    xr = (S.X_RETURN_W + S.X_RETURN_E) / 2
    for k, y in enumerate((4.0, site["y_r1"] - 2.0, site["y_r2"] + 8.0)):
        add_lamp(B, meta, "re%d" % k, (xr, float(y), S.RETURN_H - 0.18), "R2")
    add_lamp(B, meta, "pd0", (site["x_pd"] + 2.5, S.HEADING_W / 2 + 0.9, 2.72), "ZBZ_LIGHT", on=False)
    add_lamp(B, meta, "pd1", (site["x_pd"] + 7.5, S.HEADING_W / 2 + 0.9, 2.72), "ZBZ_LIGHT", on=False)
    add_lamp(B, meta, "bd", (site["x_belt_drive"], -1.0, S.HEADING_H - 0.18), "ZBZ_LIGHT", on=False)


def add_headlamps(s, prefix="g1/"):
    """The robot's work lights (an inspection robot's LED arrays): two headlamps beside the head camera aimed along its
    view (pitched down like it), one flood light above them aimed forward and up (the roof ahead), and a small ring
    light on each wrist camera aimed along that camera's axis."""
    b = s.body(prefix + "torso_link")
    for side, y in (("left", 0.075), ("right", -0.075)):
        lt = b.add_light(name="headlamp_" + side, type=mujoco.mjtLightType.mjLIGHT_SPOT, pos=[0.07, y, 0.40],
                         dir=[math.cos(0.62), 0.0, -math.sin(0.62)])
        lt.cutoff, lt.intensity, lt.range, lt.castshadow, lt.bulbradius = 44.0, HEADLAMP_CD, 30.0, SHADOWS, 0.03
    lt = b.add_light(name="flood_up", type=mujoco.mjtLightType.mjLIGHT_SPOT, pos=[0.06, 0.0, 0.46],
                     dir=[math.cos(0.30), 0.0, math.sin(0.30)])
    lt.cutoff, lt.intensity, lt.range, lt.castshadow, lt.bulbradius = 58.0, FLOOD_CD, 25.0, SHADOWS, 0.05
    for side in ("left", "right"):
        wb_ = s.body(prefix + "%s_wrist_yaw_link" % side)
        pos, quat = wrist_cam_mount(side)
        Rq = np.zeros(9)
        mujoco.mju_quat2Mat(Rq, np.asarray(quat, float))
        axis = -Rq.reshape(3, 3)[:, 2]
        lt = wb_.add_light(name="wristlight_" + side, type=mujoco.mjtLightType.mjLIGHT_SPOT, pos=list(pos),
                           dir=[float(v) for v in axis])
        lt.cutoff, lt.intensity, lt.range, lt.castshadow, lt.bulbradius = 40.0, WRIST_CD, 5.0, SHADOWS, 0.02


# ------------------------------------------------------------------------------------------------ wrist cameras
WRIST_CAM = {"pos": (0.020, -0.020, 0.085), "pitch": 0.18, "yaw": 0.20, "fovy": 65.0, "size": (640, 480),
             "depth_min": 0.07, "depth_max": 0.6}


def wrist_cam_quat(pitch, yaw):
    d = np.array([math.cos(pitch) * math.cos(yaw), math.cos(pitch) * math.sin(yaw), -math.sin(pitch)])
    z_c = -d
    up = np.array([0.0, 0.0, 1.0]) - d[2] * d
    y_c = up / np.linalg.norm(up)
    x_c = np.cross(y_c, z_c)
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.stack([x_c, y_c, z_c], 1).reshape(-1))
    return q


def wrist_cam_mount(side):
    x, y, z = WRIST_CAM["pos"]
    sgn = 1.0 if side == "right" else -1.0
    return (x, sgn * y, z), wrist_cam_quat(WRIST_CAM["pitch"], sgn * WRIST_CAM["yaw"])


def add_wrist_cameras(s, prefix="g1/"):
    for side in ("left", "right"):
        b = s.body(prefix + "%s_wrist_yaw_link" % side)
        pos, quat = wrist_cam_mount(side)
        b.add_camera(name="wrist_cam_" + side, pos=list(pos), quat=list(quat), fovy=WRIST_CAM["fovy"])


# ------------------------------------------------------------------------------------------------ the model
def build(cfg=None):
    """The cell spec for one episode's site. cfg: {"seed": int, "site": overrides, "robot": bool, "states": {...}}.
    Returns (spec, meta)."""
    from . import equip as E
    cfg = cfg or {}
    site = cfg.get("site_full") or S.layout(int(cfg.get("seed", 0)), cfg.get("site"))
    s = mujoco.MjSpec()
    s.modelname = "mine_cell"
    s.compiler.degree = False
    o = s.option
    o.timestep = 0.002
    o.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    o.cone = mujoco.mjtCone.mjCONE_PYRAMIDAL
    o.iterations = 60
    o.ls_iterations = 30
    s.memory = 1024 * 1024 * 1024
    s.visual.global_.offwidth, s.visual.global_.offheight = 1920, 1080
    s.visual.map.znear = 0.01
    s.visual.map.zfar = 400.0
    add_view_options(s)
    bank = Bank(s)
    B = Builder(s, bank)
    B.static_frames["world"] = (np.eye(3), np.zeros(3))
    meta = {"site": site, "fixtures": {}, "features": {}, "graspable": [], "loose": [], "kind": {}, "tools": {},
            "init_q": {}, "switches": {}, "displays": {}}
    add_roadways(B, site, meta)
    add_support(B, site)
    add_duct(B, site, meta)
    add_pipes_and_cables(B, site, meta)
    add_lamps(B, site, meta)
    E.add_all(B, site, meta, cfg.get("states", {}))
    if cfg.get("robot", True):
        frame = s.worldbody.add_frame()
        s.attach(g1_spec("g1"), prefix="g1/", frame=frame)
        E.add_tools_and_features(B, s, meta)
    B.flush_static()
    if cfg.get("robot", True):
        add_wrist_cameras(s)
        add_headlamps(s)
        E.add_constraints(s, meta)
        E.add_tool_constraints(s, meta)
    meta["switchable"] = dict(B.switchable)
    meta["n_geoms"] = B.n
    return s, meta


def apply_initial_state(m, d, meta):
    """Joint positions of the fixtures (meta["init_q"]); then forward kinematics."""
    J = mujoco.mjtObj.mjOBJ_JOINT
    for jn, q in meta["init_q"].items():
        j = mujoco.mj_name2id(m, J, jn)
        if j >= 0:
            d.qpos[m.jnt_qposadr[j]] = float(q)
    mujoco.mj_forward(m, d)
