"""The district's survey (cell internals): one frame for the whole site and every surveyed position, drawn per episode
from the seed within the mine's design rules (the cell manual and the survey document state the rules; the survey of
an episode, mine.survey(), states its numbers with the installation tolerance).

Frame: x east, y north, z up, the floor at z = 0 everywhere (a near-horizontal seam: the floor is flat, its unevenness
is drawn only). The heading under recovery (the 3105 return gate road) runs east from its mouth at x = 0 on the east rib
of the district return roadway to its face at x = L. The return roadway runs north (its air flows north, to the main
return); the district intake (the auxiliary haulage roadway) runs north parallel to it, west of a 22 m pillar, and the
crosscut between them, on the heading's line (y = 0), holds the two interlocked doors. The auxiliary fans stand in the
intake south of the crosscut; their duct runs north along the intake's east rib, east through the crosscut over the
doors, across the return roadway under its roof and along the heading's north roof corner to 5 m from the face.

Sides of the heading: the belt on the south (y < 0), the walkway on the north with the compressed-air and water pipes,
the cables above them and the duct in the roof corner; the distribution point is a niche cut into the north rib.
"""

from __future__ import annotations

import math

import numpy as np

# ------------------------------------------------------------------------------------------------ fixed design numbers
HEADING_W, HEADING_H = 4.8, 3.2          # the gate road being driven (rectangular coal roadway)
RETURN_W, RETURN_H = 4.6, 3.0            # the district return roadway
INTAKE_W, INTAKE_H = 4.8, 3.2            # the district intake (auxiliary haulage) roadway
PILLAR = 22.0                            # between the intake's east rib and the return's west rib
CROSSCUT_W, CROSSCUT_H = 4.0, 3.0
RETURN_Y = (-40.0, 110.0)                # the drawn extent of the return roadway
INTAKE_Y = (-75.0, 60.0)                 # ... of the intake roadway
X_RETURN_E = 0.0                         # the return roadway's east rib = the heading's mouth
X_RETURN_W = -RETURN_W
X_INTAKE_E = X_RETURN_W - PILLAR         # -26.6
X_INTAKE_W = X_INTAKE_E - INTAKE_W       # -31.4
DOOR_WALL_T = 0.6                        # a door's wall (non-combustible, >= 0.5 m)
DOOR_OPEN_W, DOOR_OPEN_H = 1.6, 2.2      # the doorway in each wall
DOOR_X = (X_INTAKE_E + 7.0, X_INTAKE_E + 14.0)   # door 1 (intake side) and door 2 (return side) walls' centre x
DUCT_D = 0.80                            # the flexible duct (anti-static, flame-retardant, Phi 800)
DUCT_Z = 2.70                            # its axis height in the roadways (bottom at 2.30 m)
DUCT_Y_HEADING = HEADING_W / 2 - 0.55    # its axis in the heading (north roof corner)
DUCT_OUTLET_FROM_FACE = 4.5              # <= 5 m in a coal heading (the mine's operating rules)
BOLT_ROW = 0.9                           # roof bolts: rows every 0.9 m, 6 per row; cable bolts 2 per row every 2 rows
ROOF_BOLTS_PER_ROW = 6
RIB_BOLTS_PER_ROW = 4
WALKWAY_SIDE = +1                        # the heading's walkway is on the north (+y) side
PIPE_AIR_Z, PIPE_WATER_Z = 1.20, 0.90    # compressed air (yellow, Phi 108), water (green, Phi 57) on the north rib
PIPE_RIB_OFFSET = 0.16                   # pipe axis off the rib
CABLE_Z = (1.70, 1.85, 2.00)             # three cables on hooks above the pipes (>= 0.3 m above them, R25 500)
AIR_OUTLET_SPACING = 50.0                # the compressed-air main's outlets in the heading
LAMP_SPACING_INTAKE = 30.0
MILEAGE_SPACING = 50.0

# the distribution point niche (north rib of the heading), the mobile substation inside it
NICHE_DEPTH, NICHE_LEN = 2.2, 13.0
SWITCHES_PD = ("KBZ1", "KBZ2", "QBZ_BELT", "QBZ_AUX", "ZBZ_LIGHT")
SWITCH_TITLES = {"KBZ1": "No.1 FEEDER - HEADING POWER", "KBZ2": "No.2 FEEDER - ROADHEADER", "QBZ_BELT": "No.3 STARTER - BELT",
                 "QBZ_AUX": "No.4 STARTER - BRIDGE CONV. / SPRAY", "ZBZ_LIGHT": "No.5 LIGHTING & SIGNALS",
                 "F0": "3105 HEADING HV FEEDER PJG-01", "R1": "RETURN PUMP STARTER", "R2": "RETURN LIGHTING UNIT"}
# which motors / loads each switch feeds (their positions come from the episode's layout)
SWITCH_LOADS = {"KBZ1": ("QBZ_BELT", "QBZ_AUX", "ZBZ_LIGHT"), "KBZ2": ("roadheader",),
                "QBZ_BELT": ("belt_drive",), "QBZ_AUX": ("bridge_conveyor", "spray_pump"), "ZBZ_LIGHT": ("heading_lamps",),
                "F0": ("transformer",), "R1": ("return_pump",), "R2": ("return_lamps",)}


def _rng(seed, tag):
    return np.random.default_rng([int(seed) & 0xFFFFFFFF, (int(seed) >> 32) & 0xFFFFFFFF, int(tag)])


def layout(seed: int, overrides: dict | None = None) -> dict:
    """The episode's site: every surveyed number, the TRUE positions (the survey document gives them with the
    installation tolerance; the cell is built at the true ones) and the hidden features (the cavities)."""
    g = _rng(seed, 0x5173)
    o = dict(overrides or {})
    L = float(o.get("length", round(float(g.uniform(150.0, 250.0)), 1)))
    x_pd = float(o.get("x_pd", round(float(g.uniform(30.0, 60.0)), 1)))
    fan_y = float(o.get("fan_y", round(float(g.uniform(-15.0, -10.0)), 2)))
    sub_y = float(o.get("sub_y", round(float(g.uniform(-38.0, -30.0)), 2)))
    jit = lambda s=0.15: float(g.uniform(-s, s))                     # installation offsets (true - drawing)
    # cavities: 1 or 2 roof falls between 60 m in-by the mouth and 30 m out-by the face, apart from the niche
    n_cav = int(o.get("n_cavities", 1 + int(g.random() < 0.5)))
    cavities = []
    lo, hi = 60.0, L - 30.0
    for k in range(n_cav):
        for _ in range(200):
            x = float(g.uniform(lo, hi))
            if abs(x - (x_pd + NICHE_LEN / 2)) < NICHE_LEN and all(abs(x - c["x"]) > 25.0 for c in cavities):
                continue
            if all(abs(x - c["x"]) > 25.0 for c in cavities):
                break
        length = float(g.uniform(3.0, 6.0))
        height = float(g.uniform(1.0, 2.5))
        width = float(g.uniform(2.4, 3.6))
        y = float(g.uniform(-0.6, 0.6))
        vol = 0.55 * length * width * height                          # an irregular dome ~ 0.55 of its box
        cavities.append({"id": "C%d" % (k + 1), "x": round(x, 2), "y": round(y, 2), "length": round(length, 2),
                         "width": round(width, 2), "height": round(height, 2), "volume_m3": round(vol, 1)})
    cavities.sort(key=lambda c: c["x"])
    for k, c in enumerate(cavities):
        c["id"] = "C%d" % (k + 1)
    # the heading's fixtures along its length
    x_t2 = round(float(g.uniform(10.0, 15.0)), 2)
    x_t1 = round(L - float(g.uniform(3.0, 5.0)), 2)
    x_belt_drive = round(float(g.uniform(16.0, 24.0)), 2)
    x_barrier = round(L - float(g.uniform(70.0, 110.0)), 2)           # the first water-barrier row, 60-200 m from the face
    outlets = [round(x, 2) for x in np.arange(25.0, L - 10.0, AIR_OUTLET_SPACING)]
    site = {
        "seed": int(seed), "length": L, "x_pd": x_pd, "fan_y": fan_y, "sub_y": sub_y,
        "cavities": cavities, "x_t2": x_t2, "x_t1": x_t1, "x_belt_drive": x_belt_drive, "x_barrier": x_barrier,
        "air_outlets": outlets,
        "mixing_point": {"x": round(X_RETURN_W / 2 + jit(0.10), 3), "y": round(15.0 + jit(0.3), 3),
                         "z": RETURN_H - 0.25},
        "x_t_return": None,
        "y_t_return": round(float(g.uniform(65.0, 80.0)), 2),
        "y_r1": round(float(g.uniform(38.0, 46.0)), 2), "y_r2": round(float(g.uniform(50.0, 58.0)), 2),
        "robot_start": (round(X_INTAKE_W + 2.6 + jit(0.2), 3), round(float(g.uniform(-62.0, -45.0)), 3),
                        round(math.pi / 2 + float(g.uniform(-0.6, 0.6)), 4)),
        "offsets": {},
    }
    # installation offsets of the operated equipment (true = drawing + offset), drawn in a fixed order
    for name in ("starter", "tee", "fan_main", "fan_standby", "F0", "R1", "R2", *SWITCHES_PD, "toolbox",
                 *["outlet_%d" % i for i in range(len(outlets))], "hook_M"):
        site["offsets"][name] = (round(jit(), 3), round(jit(), 3))
    site.update(o.get("extra", {}))
    return site


# ------------------------------------------------------------------------------------------------ derived positions
def fan_station(site):
    """The fans, the tee and the starter in the intake (drawing positions plus the installation offsets)."""
    y0 = site["fan_y"]
    off = site["offsets"]
    x_axis = X_INTAKE_E - 0.95                                          # the fans' axes along the east rib
    st = {
        "fan_main": {"x": x_axis - 0.55 + off["fan_main"][0] * 0.2, "y": y0, "z": 0.78},
        "fan_standby": {"x": x_axis + 0.30 + off["fan_standby"][0] * 0.2, "y": y0, "z": 0.78},
        "tee": {"x": x_axis - 0.1 + off["tee"][0] * 0.3, "y": y0 + 3.0 + off["tee"][1], "z": 0.80},
        "starter": {"x": X_INTAKE_E - 0.55 + off["starter"][0] * 0.3, "y": y0 - 5.5 + off["starter"][1], "z": 0.0,
                    "yaw": math.pi},                                     # its front faces west (the walkway)
        "ks": {"x": X_INTAKE_E - 0.35, "y": y0 - 7.4, "z": 1.10},        # the monitoring outstation (KJ)
    }
    st["coupling"] = {"x": st["tee"]["x"], "y": st["tee"]["y"] + 1.25, "z": 0.80}   # the duct's quick coupling ring
    return st


def substation(site):
    """The district substation chamber off the intake's west rib; F0 is its middle cabinet."""
    y0 = site["sub_y"]
    off = site["offsets"]["F0"]
    return {"chamber": {"x0": X_INTAKE_W - 6.0, "x1": X_INTAKE_W, "y0": y0 - 4.0, "y1": y0 + 4.0, "h": 3.4},
            "F0": {"x": X_INTAKE_W - 5.35 + off[0] * 0.3, "y": y0 + off[1], "yaw": 0.0},
            "cabinets": [y0 - 1.9, y0, y0 + 1.9]}


def pd_switch_positions(site):
    """The distribution point's switches in the niche, west to east, fronts facing south (into the heading)."""
    x0 = site["x_pd"] + 0.9
    out = {}
    for i, name in enumerate(SWITCHES_PD):
        ox, oy = site["offsets"][name]
        out[name] = {"x": round(x0 + i * 1.25 + ox * 0.3, 3), "y": round(HEADING_W / 2 + NICHE_DEPTH - 0.55 + oy * 0.2, 3),
                     "yaw": -math.pi / 2}
    out["transformer"] = {"x": site["x_pd"] + 6.3 + 1.9, "y": HEADING_W / 2 + NICHE_DEPTH - 0.65, "yaw": 0.0}
    return out


def return_switch_positions(site):
    """R1 (the return roadway's pump starter) and R2 (its lighting unit) on the return roadway's east rib."""
    out = {}
    for name, y in (("R1", site["y_r1"]), ("R2", site["y_r2"])):
        ox, oy = site["offsets"][name]
        out[name] = {"x": round(X_RETURN_E - 0.45 + ox * 0.2, 3), "y": round(y + oy, 3), "yaw": math.pi}
    return out


def motor_positions(site):
    """Where each motor / load of the switches is (for the 20 m gas checks before power goes back)."""
    L = site["length"]
    return {"roadheader": (L - 6.0, 0.0), "bridge_conveyor": (L - 18.0, -0.9), "spray_pump": (L - 24.0, -1.6),
            "belt_drive": (site["x_belt_drive"], -1.6), "heading_lamps": (site["x_pd"] + 5.0, 1.8),
            "return_pump": (X_RETURN_W / 2 + 1.3, site["y_r1"] + 2.0), "return_lamps": (X_RETURN_W / 2, site["y_r2"]),
            "transformer": (site["x_pd"] + 8.2, HEADING_W / 2 + 1.5)}


def check_points(site):
    """The discharge plan's gas check points in the heading: every 50 m from the mouth, the distribution point, the
    motors, the face, plus every roof cavity the plan's author cannot know about (those the robot must find)."""
    L = site["length"]
    pts = [{"id": "P%02d" % i, "x": round(x, 1), "what": "every 50 m"} for i, x in enumerate(np.arange(50.0, L - 5.0, 50.0), 1)]
    pts.append({"id": "PD", "x": site["x_pd"] + 5.0, "what": "distribution point"})
    pts.append({"id": "FACE", "x": round(L - 3.0, 1), "what": "face"})
    return pts


def roof_z(x, y):
    """The roof height at a point of the heading (the cavities rise above it)."""
    return HEADING_H


def in_heading(x, y):
    return 0.0 <= x <= 1e9 and abs(y) <= HEADING_W / 2


if __name__ == "__main__":
    import json
    print(json.dumps(layout(1), indent=1)[:3000])
