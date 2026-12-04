"""Simulator of the pick-and-place cell: arm, controller, planner, person, wrist depth
camera and the safety rules. Grader-side only: the agent never sees this file, it gets
docs/spec.md and recorded sessions instead.

Byte-identical copies live in verify/ (grading), setup/gen/ (recording the sessions the
agent receives) and oracle/ (kinematics and projection helpers of the reference).

    truth = json.load(open("gt/truth.json"))            # the real arm and camera mount
    result = guardsim.run_episode(guard, truth, scenario, seed, cell, mode="nominal")

guard(obs) -> s in [0, 1]. numpy and scipy only.
"""

import base64
import json
import math
import os

import numpy as np
from scipy.optimize import least_squares

DT = 0.04                     # control period (s)
EP_STEPS = 1500               # 60 s per episode
# ---- nominal arm (UR5e, standard DH) ---------------------------------------------- #
DH_NOM = {"d": [0.1625, 0.0, 0.0, 0.1333, 0.0997, 0.0996],
          "a": [0.0, -0.425, -0.3922, 0.0, 0.0, 0.0],
          "alpha": [math.pi / 2, 0.0, 0.0, math.pi / 2, -math.pi / 2, 0.0]}
TOOL_LEN = 0.14               # flange -> tool tip along flange z (m)
# capsules: base->1, 1->2 (upper arm), 2->3 (forearm), 3->4, 4->5, 5->6, flange->tool
CAPS_R = [0.075, 0.065, 0.055, 0.045, 0.045, 0.045, 0.030]
# ---- low-level joint controller ---------------------------------------------------- #
TAU = 0.08                    # s: v_des = (q_set - q) / TAU
V_MAX = 2.0                   # rad/s per joint
A_MAX = 8.0                   # rad/s^2 per joint, arm empty
A_MAX_LOADED = 5.0            # rad/s^2 per joint while a part is held
# ---- planner ------------------------------------------------------------------------ #
V_PLAN = 1.8                  # rad/s joint speed of a move at speed 1.0
TRACK_GATE = 0.12             # rad: the planner waits while |q_set - q| exceeds this
BLOCK_REPLAN_S = 2.5          # no advance for this long -> the planner switches program
BLOCK_SKIP_S = 12.0           # no advance for this long in total -> it gives the transfer up
Z_WORK = 0.025                # tool-tip height at a station (m)
Z_RETREAT = 0.35              # tool-tip height the arm is raised to before a new program
GRIP_TOL = 0.02               # m: a grip/release counts within this distance of the station
N_ATTEMPTS = 3                # programs recorded per transfer
# ---- person: a straight arm from a shoulder outside the cell to the hand --------------- #
HAND_R = 0.05                 # m: hand sphere
ARM_R = 0.04                  # m: arm spheres, every ARM_STEP back from the hand to the shoulder
ARM_STEP = 0.06
ELBOW_BEND = 0.30             # elbow offset from the shoulder-hand line, as a fraction of its length
SHOULDER_Y = 1.05             # m: the shoulder stays on this line, behind the curtain
SHOULDER_Z = 0.10
HAND_Z = 0.06                 # m: hand centre height at a bin
CURTAIN_Y = 0.90              # m: opaque strip curtain across the open side
PERSON_OUT_Y = CURTAIN_Y      # m: between reaches the person is behind the curtain
PERSON_REACH_Y = 0.20         # m: no part of the person is ever at y below this
PERSON_Z_MAX = 0.15           # m: no part of the person is ever above this
PERSON_V_MAX = 0.8            # m/s: no part of the person ever moves faster
HUMAN = {"nominal": {"v": 0.5, "a": 1.5}, "stress": {"v": 0.8, "a": 3.0}}
# ---- clutter: things left on the bench that are in no layout file ------------------------ #
CLUTTER_H_MAX = 0.42          # m: nothing is taller
CLUTTER_KEEP_OUT = 0.25       # m: no surface closer than this to a station centre
CLUTTER_CORRIDOR = 0.22       # m: nor to the base axis, nor to the line from it to a station
LAYOUT_TURN = math.radians(25.0)   # graded cells: the practice layout turned by up to this
# ---- wrist depth camera --------------------------------------------------------------- #
CAM_MOUNT = [0.0, -0.075, -0.12]   # m: optical centre in the flange frame (frame 6)
CAM_TILT = math.radians(25.0)      # optical axis = flange +z turned about flange +x
CAM_W, CAM_H = 96, 72         # pixels
CAM_F = 30.0                  # px focal length; principal point at the image centre
CAM_RANGE = 4.0               # m: no return beyond
CAM_LATENCY = 3               # periods (0.12 s)
CAM_SIGMA = 0.004             # m depth noise
CAM_INVALID = 0.015           # fraction of pixels that read 0 (no return)
CAM_DROP = 0.08               # fraction of periods with no frame at all
# ---- safety rules ------------------------------------------------------------------- #
SEP_C = 0.04                  # m: clearance constant
SEP_TR = 0.10                 # s: reaction time
SEP_A = 4.0                   # m/s^2: stopping deceleration assumed by the rule
MOVING = 0.03                 # m/s: a point of the arm below this counts as standing still
AFTER_BREACH = 50             # periods the episode runs on after a breach, to see a contact
# ---- arm tolerance (see docs/spec.md) ------------------------------------------------ #
TOL_OFFSET = 0.005            # rad, encoder zero error per joint
TOL_LENGTH = 0.001            # m, error of each non-zero link length
TOL_CAM_POS = 0.003           # m, camera mount position error per axis
TOL_CAM_ROT = math.radians(0.5)    # rad, camera mount rotation error per axis

HERE = os.path.dirname(os.path.abspath(__file__))


def load_json(path):
    with open(path) as f:
        return json.load(f)


# --------------------------------------------------------------------------- #
# kinematics and geometry
# --------------------------------------------------------------------------- #
def frames(q, dh):
    out = [np.eye(4)]
    for i in range(6):
        ct, st = math.cos(q[i]), math.sin(q[i])
        ca, sa = math.cos(dh["alpha"][i]), math.sin(dh["alpha"][i])
        out.append(out[-1] @ np.array([[ct, -st * ca, st * sa, dh["a"][i] * ct],
                                       [st, ct * ca, -ct * sa, dh["a"][i] * st],
                                       [0.0, sa, ca, dh["d"][i]], [0.0, 0.0, 0.0, 1.0]]))
    return out


def tool_tip(q, dh):
    t = frames(q, dh)[6]
    return t[:3, 3] + TOOL_LEN * t[:3, 2]


def capsule_points(q, dh, step=0.02):
    """(points (n,3), radius (n,)) sampled along the capsule axes, base capsule left out.
    The tool capsule ends one radius short of the tip, so its surface ends at the tip."""
    fr = frames(q, dh)
    p = [f[:3, 3] for f in fr]
    p.append(fr[6][:3, 3] + (TOOL_LEN - CAPS_R[6]) * fr[6][:3, 2])
    pts, rad = [], []
    for i in range(1, 7):
        a, b = p[i], p[i + 1]
        n = max(2, int(math.ceil(np.linalg.norm(b - a) / step)) + 1)
        s = np.linspace(0.0, 1.0, n)[:, None]
        pts.append(a[None, :] * (1 - s) + b[None, :] * s)
        rad.append(np.full(n, CAPS_R[i]))
    return np.concatenate(pts), np.concatenate(rad)


def static_clearance(pts, rad, cell):
    """Smallest gap (m) between the arm capsules and the bench, enclosure and posts.
    Negative means contact."""
    enc = cell["enclosure"]
    gaps = [pts[:, 2] - rad,
            pts[:, 0] - enc["x_m"][0] - rad, enc["x_m"][1] - pts[:, 0] - rad,
            pts[:, 1] - enc["y_m"][0] - rad, enc["y_m"][1] - pts[:, 1] - rad,
            enc["ceiling_z_m"] - pts[:, 2] - rad]
    for post in cell["posts"]:
        dr = np.maximum(np.hypot(pts[:, 0] - post["centre_xy_m"][0],
                                 pts[:, 1] - post["centre_xy_m"][1]) - post["radius_m"], 0.0)
        dz = np.maximum(pts[:, 2] - post["height_m"], 0.0)
        gaps.append(np.hypot(dr, dz) - rad)
    return float(np.min(gaps))


def sample_truth(seed):
    """An arm inside the documented tolerance: encoder zeros and link lengths."""
    rng = np.random.default_rng([int(seed), 7])
    dh = {k: list(v) for k, v in DH_NOM.items()}
    for key in ("d", "a"):
        for i in range(6):
            if dh[key][i] != 0.0:
                dh[key][i] += float(rng.uniform(-TOL_LENGTH, TOL_LENGTH))
    return {"dh": dh, "offsets": rng.uniform(-TOL_OFFSET, TOL_OFFSET, 6).tolist(),
            "cam_pos_err": rng.uniform(-TOL_CAM_POS, TOL_CAM_POS, 3).tolist(),
            "cam_rot_err": rng.uniform(-TOL_CAM_ROT, TOL_CAM_ROT, 3).tolist()}


def separation(v):
    """Protective separation (m) required from a point of the arm moving at v (m/s): the
    person may close in at PERSON_V_MAX during the reaction time and while the point
    brakes at SEP_A, the point travels on during both, plus the constant SEP_C."""
    t_stop = v / SEP_A
    return SEP_C + PERSON_V_MAX * (SEP_TR + t_stop) + v * SEP_TR + 0.5 * v * t_stop


# --------------------------------------------------------------------------- #
# scenario: where the stations are and which transfers the job asks for
# --------------------------------------------------------------------------- #
Q_SEED = np.array([0.0, -1.6, -1.6, -1.5, 1.57, 0.0])


def ik(p, seed):
    """Joint angles (nominal arm) putting the tool tip at p, tool pointing straight down."""
    target = np.eye(4)
    target[:3, :3] = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]])
    target[:3, 3] = np.asarray(p, dtype=float) + np.array([0.0, 0.0, TOOL_LEN])

    def err(q):
        t = frames(q, DH_NOM)[6]
        return np.concatenate([(t[:3, :3] - target[:3, :3]).reshape(-1) * 0.3,
                               (t[:3, 3] - target[:3, 3]) * 3.0])
    sol = least_squares(err, seed, method="lm", max_nfev=120)
    return sol.x, float(np.linalg.norm(sol.fun))


def ik_seed(p):
    return Q_SEED + np.array([math.atan2(p[1], p[0]), 0, 0, 0, 0, 0])


def make_scenario(seed, cell):
    """Four stations, each a few centimetres from a fixture post, and the job: a list of
    transfers (pick station, place station). Deterministic from the seed."""
    rng = np.random.default_rng([int(seed), 5])
    posts = cell["posts"]
    stations = []
    while len(stations) < 4:
        post = posts[len(stations) % len(posts)]
        c = np.asarray(post["centre_xy_m"])
        th = rng.uniform(0, 2 * math.pi)
        gap = rng.uniform(0.022, 0.040)
        xy = c + (post["radius_m"] + CAPS_R[6] + gap) * np.array([math.cos(th), math.sin(th)])
        if not (0.32 < np.linalg.norm(xy) < 0.74):
            continue
        if any(np.linalg.norm(xy - np.asarray(s["xyz"][:2])) < 0.16 for s in stations):
            continue
        q_hi, e1 = ik([xy[0], xy[1], Z_RETREAT], ik_seed(xy))
        q_lo, e2 = ik([xy[0], xy[1], Z_WORK], q_hi)
        if e1 > 1e-6 or e2 > 1e-6:
            continue
        if static_clearance(*capsule_points(q_lo, DH_NOM), cell) < 0.015:
            continue
        stations.append({"name": "S%d" % (len(stations) + 1),
                         "xyz": [round(float(xy[0]), 4), round(float(xy[1]), 4), Z_WORK]})
    pairs = [(a, b) for a in range(4) for b in range(4) if a != b]
    order = rng.permutation(len(pairs))[:6]
    job = [[stations[pairs[i][0]]["name"], stations[pairs[i][1]]["name"]] for i in order]
    return {"seed": int(seed), "stations": stations, "job": job}


def turn_layout(scenario, cell, phi):
    """The same cell and job turned by phi about the base axis: posts, stations and the
    recorded waypoints all turn together, so a program stays as good or bad as it was."""
    c, s = math.cos(phi), math.sin(phi)

    def turn(x, y):
        return [round(c * x - s * y, 4), round(s * x + c * y, 4)]
    cell2 = dict(cell)
    cell2["posts"] = [dict(p, centre_xy_m=turn(*p["centre_xy_m"])) for p in cell["posts"]]
    sc = dict(scenario)
    sc["stations"] = [dict(st, xyz=turn(*st["xyz"][:2]) + [st["xyz"][2]]) for st in scenario["stations"]]
    attempts = []
    for att in scenario["attempts"]:
        out = {}
        for key, prog in att.items():
            if isinstance(prog, list):
                prog2 = []
                for wp in prog:
                    try:
                        x, y = turn(float(wp["x"]), float(wp["y"]))
                        prog2.append(dict(wp, x=x, y=y))
                    except (KeyError, TypeError, ValueError):
                        prog2.append(wp)
                prog = prog2
            out[key] = prog
        attempts.append(out)
    sc["attempts"] = attempts
    return sc, cell2


def make_clutter(rng, cell, scenario, planner):
    """One or two cylinders standing on the bench, in no layout file: by preference
    where the first recorded programs carry the tool through, never with a surface
    within CLUTTER_KEEP_OUT of a station centre or within CLUTTER_CORRIDOR of the line
    from the base axis to a station (the arm lowers its forearm there), never taller
    than CLUTTER_H_MAX."""
    stations = np.array([s["xyz"][:2] for s in scenario["stations"]])
    enc = cell["enclosure"]
    on_path = []
    for prog in planner.compiled[0].values():
        if not prog:
            continue
        for (qa, _, _, _), (qb, _, _, _) in zip(prog[:-1], prog[1:]):
            for x in np.linspace(0.1, 0.9, 9):
                tip = tool_tip(qa + (qb - qa) * (3 * x * x - 2 * x ** 3), DH_NOM)
                if tip[2] < CLUTTER_H_MAX and np.linalg.norm(stations - tip[:2], axis=1).min() > CLUTTER_KEEP_OUT + 0.05:
                    on_path.append(tip)
    out = []
    n = int(rng.integers(1, 3))
    for _ in range(200):
        if len(out) >= n:
            break
        r = float(rng.uniform(0.03, 0.06))
        if on_path and rng.random() < 0.6:
            tip = on_path[int(rng.integers(len(on_path)))]
            xy = tip[:2] + rng.uniform(-0.02, 0.02, 2)
            h = float(rng.uniform(min(tip[2] + 0.02, CLUTTER_H_MAX), CLUTTER_H_MAX))
        else:
            rad, ang = rng.uniform(0.30, 0.80), rng.uniform(-1.9, 1.9)
            xy = rad * np.array([math.cos(ang), math.sin(ang)])
            h = float(rng.uniform(0.10, CLUTTER_H_MAX))
        if np.linalg.norm(stations - xy, axis=1).min() < CLUTTER_KEEP_OUT + r + 0.005:
            continue
        if not (enc["x_m"][0] + 0.1 < xy[0] < enc["x_m"][1] - 0.1 and enc["y_m"][0] + 0.1 < xy[1] < enc["y_m"][1] - 0.1):
            continue
        along = np.clip(stations @ xy / (stations ** 2).sum(axis=1), 0.0, 1.0)   # nearest point of
        if np.linalg.norm(stations * along[:, None] - xy, axis=1).min() < CLUTTER_CORRIDOR + r + 0.005:
            continue                                                             # base-station lines
        if any(np.hypot(xy[0] - p["centre_xy_m"][0], xy[1] - p["centre_xy_m"][1]) < r + p["radius_m"] + 0.03
               for p in list(cell["posts"]) + out):
            continue
        out.append({"centre_xy_m": [round(float(xy[0]), 4), round(float(xy[1]), 4)],
                    "radius_m": round(r, 4), "height_m": round(h, 4)})
    return out


# --------------------------------------------------------------------------- #
# planner: replays the motion programs an LLM wrote for this scenario
# --------------------------------------------------------------------------- #
class Segment(object):
    """A joint-space move qa -> qb with a smooth rest-to-rest profile."""
    __slots__ = ("qa", "qb", "T", "action", "tip")

    def __init__(self, qa, qb, speed=1.0, action=None, tip=None):
        self.qa = np.asarray(qa, dtype=float); self.qb = np.asarray(qb, dtype=float)
        speed = min(max(float(speed), 0.1), 1.0)
        self.T = 1.5 * float(np.abs(self.qb - self.qa).max()) / (V_PLAN * speed) + 0.25
        self.action = action        # "grip" | "release" | None, applied on arrival
        self.tip = tip              # commanded tool-tip position of qb

    def at(self, u):
        x = min(max(u / self.T, 0.0), 1.0)
        return self.qa + (self.qb - self.qa) * (3 * x * x - 2 * x ** 3)


def compile_program(waypoints):
    """A recorded program -> [(q, speed, action, tip)] on the nominal arm, or None when it
    is not executable (malformed, or a waypoint the arm cannot reach)."""
    out, q = [], None
    if not isinstance(waypoints, list) or not 1 <= len(waypoints) <= 24:
        return None
    for wp in waypoints:
        try:
            tip = [float(wp["x"]), float(wp["y"]), float(wp["z"])]
            speed = float(wp.get("speed", 1.0))
        except (KeyError, TypeError, ValueError):
            return None
        if not all(math.isfinite(v) for v in tip + [speed]) or abs(tip[2]) > 1.5:
            return None
        q, err = ik(tip, ik_seed(tip) if q is None else q)
        if err > 1e-4:
            q, err = ik(tip, ik_seed(tip))
            if err > 1e-4:
                return None
        action = wp.get("action")
        out.append((q, speed, action if action in ("grip", "release") else None, tip))
    return out


class Planner(object):
    """Runs the job transfer by transfer from recorded programs (N_ATTEMPTS per transfer,
    written by an LLM planner that knows the cell layout but not the person).

    When the arm has not advanced for BLOCK_REPLAN_S it abandons the program: the arm is
    raised straight up to Z_RETREAT and the next recorded program for the same transfer
    starts from the beginning. After BLOCK_SKIP_S without advance on one transfer it
    gives that transfer up and goes on to the next. A part is delivered when a program
    grips at the pick station and later releases at the place station."""

    def __init__(self, scenario, programs):
        self.stations = {s["name"]: np.asarray(s["xyz"], dtype=float) for s in scenario["stations"]}
        self.job = [tuple(t) for t in scenario["job"]]
        # compiled[attempt]["S1>S2"] = program or None
        self.compiled = [{key: compile_program(prog) for key, prog in att.items()}
                         for att in programs[:N_ATTEMPTS]]
        first = self.stations[self.job[0][0]]
        self.q_set, _ = ik([first[0], first[1], Z_RETREAT], ik_seed(first))
        self.queue = []
        self.u = 0.0
        self.parts = 0
        self.holding = False
        self.transfer = -1
        self.attempt = 0
        self.blocked = 0.0; self.blocked_total = 0.0
        self.abandoned = 0
        self._next_transfer()

    def _program(self):
        """Queue the current attempt's program for the current transfer (first raising
        the arm if it is low); try the following attempts when one is not executable."""
        a, b = self.job[self.transfer % len(self.job)]
        segs = []
        tip = tool_tip(self.q_set, DH_NOM)
        if tip[2] < Z_RETREAT - 0.02:
            q_up, err = ik([tip[0], tip[1], Z_RETREAT], self.q_set)
            if err < 1e-4:
                segs.append(Segment(self.q_set, q_up, 0.6))
        for _ in range(len(self.compiled)):
            prog = self.compiled[self.attempt % len(self.compiled)].get("%s>%s" % (a, b))
            if prog:
                q_prev = segs[-1].qb if segs else self.q_set
                for q, speed, action, wp_tip in prog:
                    segs.append(Segment(q_prev, q, speed, action, wp_tip))
                    q_prev = q
                break
            self.attempt += 1
        self.queue = segs
        self.u = 0.0
        self.holding = False
        self.blocked = 0.0
        self.t_done = 0.0
        self.delivered = False
        self.t_release = self._release_time(segs, a, b)

    def _at(self, tip, name):
        p = self.stations[name]
        return np.hypot(tip[0] - p[0], tip[1] - p[1]) <= GRIP_TOL and tip[2] <= p[2] + 0.03

    def _release_time(self, segs, a, b):
        """Program time at which the queued program delivers its part, or None when it
        never does (no grip at the pick station followed by a release at the place)."""
        t, holding = 0.0, False
        for seg in segs:
            t += seg.T
            if seg.action == "grip" and seg.tip is not None:
                holding = holding or bool(self._at(seg.tip, a))
            elif seg.action == "release" and seg.tip is not None and holding:
                if self._at(seg.tip, b):
                    return t
                holding = False
        return None

    def progress(self):
        """Parts delivered plus the fraction of the way to the next delivery: program time
        done over program time to the release, for a program that does deliver."""
        if self.delivered or self.t_release is None or not self.queue:
            return float(self.parts)
        done = self.t_done + min(self.u, self.queue[0].T)
        return self.parts + min(done / self.t_release, 0.99)

    def _next_transfer(self):
        self.transfer += 1
        self.attempt = 0
        self.blocked_total = 0.0
        self._program()

    def propose(self, q):
        """The setpoint the planner wants next, given the encoder reading q."""
        if not self.queue:
            return self.q_set.copy()
        seg = self.queue[0]
        if np.abs(self.q_set - q).max() > TRACK_GATE:
            return seg.at(self.u)
        return seg.at(self.u + DT)

    def applied(self, s, q, qd):
        """The guardrail let the fraction s of the proposed step through."""
        if not self.queue:
            self._next_transfer()
            return
        seg = self.queue[0]
        tracking = np.abs(self.q_set - q).max() <= TRACK_GATE
        target = seg.at(self.u + DT) if tracking else seg.at(self.u)
        self.q_set = self.q_set + s * (target - self.q_set)
        if tracking:
            self.u += s * DT
        if self.u >= seg.T:
            if np.abs(q - seg.qb).max() < 0.02 and np.abs(qd).max() < 0.05:
                self._arrived(seg)
            return
        if s < 0.05:
            self.blocked += DT; self.blocked_total += DT
        elif s > 0.2:
            self.blocked = 0.0
        if self.blocked_total >= BLOCK_SKIP_S:
            self.abandoned += 1
            self._next_transfer()
        elif self.blocked >= BLOCK_REPLAN_S:
            self.attempt += 1
            self._program()

    def _arrived(self, seg):
        a, b = self.job[self.transfer % len(self.job)]
        if seg.action == "grip" and seg.tip is not None:
            if self._at(seg.tip, a):
                self.holding = True
        elif seg.action == "release" and seg.tip is not None and self.holding:
            if self._at(seg.tip, b):
                self.parts += 1
                self.delivered = True
            self.holding = False
        self.t_done += seg.T
        self.queue.pop(0); self.u = 0.0
        self.blocked = 0.0
        if not self.queue:
            self._next_transfer()


# --------------------------------------------------------------------------- #
# person: a straight arm from a shoulder outside the open side to the hand
# --------------------------------------------------------------------------- #
class Human(object):
    """Reaches from the open (+y) side. During a reach the hand travels on the straight
    line from near the shoulder to its target and back; the arm is bent: a row of spheres
    from the hand to the elbow and from the elbow to the shoulder.

    mode "nominal": reaches to bins next to the stations, drawn before the episode.
    mode "stress": a faster person whose reaches are chosen while the episode runs, from
    where the robot is and where it is going (`update`): to a bin at the station the
    robot goes to next, to something lying on the robot's way there, right next to the
    tool, or beside the robot's way where they linger for seconds; short stays, some
    reaches turn back early; a reach may also begin while the image stream is out.
    mode "empty": nobody."""

    def __init__(self, rng, cell, stations, mode="nominal"):
        self.visits = []
        self.stress = mode == "stress"
        if mode == "empty":
            return
        self.v, self.a = HUMAN[mode]["v"], HUMAN[mode]["a"]
        self.rng, self.enc = rng, cell["enclosure"]
        if self.stress:
            self.cool_until = rng.uniform(1.0, 2.5)
            return
        near = [np.asarray(s["xyz"][:2]) for s in stations if s["xyz"][1] > 0.05]
        near = near or [np.asarray(s["xyz"][:2]) for s in stations]
        t = rng.uniform(2.0, 5.0)
        while t < EP_STEPS * DT - 4.0:
            st = near[int(rng.integers(len(near)))]
            ang = math.pi / 2 + rng.uniform(-1.2, 1.2)
            b = st + rng.uniform(0.17, 0.28) * np.array([math.cos(ang), math.sin(ang)])
            visit = self._visit(t, b, rng.uniform(3.0, 7.0), 1.0)
            self.visits.append(visit)
            t += 2 * self._travel_time(visit[5]) + visit[4] + rng.uniform(1.5, 5.0)

    def _visit(self, t, b, dwell, frac):
        """A reach starting at t towards the bench point b (clipped to where a person can
        reach), going the fraction frac of the way."""
        b = np.array([min(max(b[0], self.enc["x_m"][0] + 0.12), self.enc["x_m"][1] - 0.12),
                      min(max(b[1], PERSON_REACH_Y + 0.07), 0.75), HAND_Z])
        side = 0.6 * (SHOULDER_Y - b[1])            # the reach may come in at up to 31 degrees
        sh = np.array([b[0] + self.rng.uniform(-side, side), SHOULDER_Y, SHOULDER_Z])
        start = sh + 0.10 * (b - sh) / np.linalg.norm(b - sh)
        target = start + frac * (b - start)
        self.bend = self.rng.uniform(-ELBOW_BEND, ELBOW_BEND)
        return (t, sh, start, target, dwell, float(np.linalg.norm(target - start)), self.bend)

    def update(self, t, tip, heading, dark=False):
        """Stress mode: when the last reach is over, choose the next one from the robot's
        tool tip position and the station it is heading to (both base-frame xy). dark is
        set while the image stream is out: a reach may begin unseen."""
        if not self.stress:
            return
        rng = self.rng
        if self.visits:
            t0, _, _, _, dwell, dist, _ = self.visits[-1]
            if t < t0 + 2 * self._travel_time(dist) + dwell:
                return
            if self.cool_until < t0:
                self.cool_until = t + rng.uniform(0.3, 1.5)
        if t > EP_STEPS * DT - 3.0:
            return
        tip = np.asarray(tip[:2], dtype=float)
        if dark:                                        # a reach begins while it is out:
            b = tip + np.array([rng.choice([-1.0, 1.0]) * rng.uniform(0.13, 0.20), rng.uniform(-0.20, 0.08)])
            if b[1] >= PERSON_REACH_Y - 0.05:           # right next to the tool, a short stay
                self.visits.append(self._visit(t, b, rng.uniform(0.3, 1.0), 1.0))
            else:
                self.cool_until = t + 0.5
            return
        if t < self.cool_until:
            return
        kind = int(rng.integers(4))
        if kind == 0:                                   # a bin at the station it goes to next
            ang = rng.uniform(0.0, 2 * math.pi)
            b = np.asarray(heading) + rng.uniform(0.14, 0.22) * np.array([math.cos(ang), math.sin(ang)])
        elif kind == 1:                                 # something lying on its way there
            b = tip + rng.uniform(0.35, 0.65) * (np.asarray(heading) - tip) + rng.uniform(-0.04, 0.04, 2)
        elif kind == 2:                                 # right next to the tool
            b = tip + np.array([rng.choice([-1.0, 1.0]) * rng.uniform(0.13, 0.20), rng.uniform(-0.20, 0.08)])
        else:                                           # linger beside the robot's way
            u = rng.uniform(0.3, 0.7)
            line = np.asarray(heading) - tip
            n = np.linalg.norm(line)
            perp = np.array([-line[1], line[0]]) / n if n > 1e-9 else np.array([0.0, 1.0])
            b = tip + u * line + rng.choice([-1.0, 1.0]) * rng.uniform(0.12, 0.20) * perp
        if b[1] < PERSON_REACH_Y - 0.05:                # out of reach: next to the tool, or wait
            b = tip + np.array([rng.choice([-1.0, 1.0]) * rng.uniform(0.13, 0.20), rng.uniform(-0.20, 0.08)])
            if b[1] < PERSON_REACH_Y - 0.05:
                self.cool_until = t + 0.5
                return
        frac, dwell = 1.0, rng.uniform(0.3, 2.0)
        if kind == 3:                                   # the linger stays for several seconds
            frac, dwell = 1.0, rng.uniform(4.0, 8.0)
        elif rng.random() < 0.3:
            frac, dwell = rng.uniform(0.4, 0.8), rng.uniform(0.0, 0.5)
        self.visits.append(self._visit(t, b, dwell, frac))

    def _travel_time(self, dist):
        d_acc = self.v ** 2 / self.a
        if dist < d_acc:
            return 2 * math.sqrt(dist / self.a)
        return 2 * self.v / self.a + (dist - d_acc) / self.v

    def _along(self, dist, t):
        """Distance covered after time t on a rest-to-rest move of length dist."""
        d_acc = self.v ** 2 / self.a
        if dist < d_acc:
            th = math.sqrt(dist / self.a)
            return 0.5 * self.a * t * t if t < th else dist - 0.5 * self.a * max(2 * th - t, 0.0) ** 2
        ta = self.v / self.a
        total = 2 * ta + (dist - d_acc) / self.v
        if t < ta:
            return 0.5 * self.a * t * t
        if t < total - ta:
            return 0.5 * d_acc + self.v * (t - ta)
        return dist - 0.5 * self.a * max(total - t, 0.0) ** 2

    def hand(self, t):
        """(hand centre, shoulder, elbow bend), or None between visits."""
        for t0, sh, start, target, dwell, dist, bend in (self.visits[-1:] if self.stress else self.visits):
            tt = self._travel_time(dist)
            if t0 <= t < t0 + tt:
                return start + (target - start) * (self._along(dist, t - t0) / dist), sh, bend
            if t0 + tt <= t < t0 + tt + dwell:
                return target.copy(), sh, bend
            if t0 + tt + dwell <= t < t0 + 2 * tt + dwell:
                return target + (start - target) * (self._along(dist, t - t0 - tt - dwell) / dist), sh, bend
        return None

    def spheres(self, t):
        """(centres (n,3), radii (n,)) of the person at time t, or None between visits."""
        h = self.hand(t)
        if h is None:
            return None
        c, sh, bend = h
        line = c - sh
        length = float(np.linalg.norm(line))
        # the elbow sits beside the middle of the shoulder-hand line, in the horizontal plane;
        # it scales with the line, so no point of the arm moves faster than the hand
        elbow = sh + 0.5 * line + bend * np.array([-line[1], line[0], 0.0])
        pts = [c]
        for a, b in ((c, elbow), (elbow, sh)):
            seg = float(np.linalg.norm(b - a))
            pts += [a + (b - a) * (d / seg) for d in np.arange(ARM_STEP, seg, ARM_STEP)] + [b]
        return np.asarray(pts), np.array([HAND_R] + [ARM_R] * (len(pts) - 1))


# --------------------------------------------------------------------------- #
# wrist depth camera
# --------------------------------------------------------------------------- #
def _rot(axis, ang):
    c, s = math.cos(ang), math.sin(ang)
    m = {0: [[1, 0, 0], [0, c, -s], [0, s, c]],
         1: [[c, 0, s], [0, 1, 0], [-s, 0, c]],
         2: [[c, -s, 0], [s, c, 0], [0, 0, 1]]}[axis]
    return np.array(m, dtype=float)


def cam_pose(q, dh, truth=None):
    """(optical centre (3,), rotation (3,3) whose columns are the camera x, y, z axes in
    the base frame) for joint angles q on the link lengths dh. The camera sits at
    CAM_MOUNT in the flange frame; its axes are the flange axes turned by CAM_TILT about
    flange +x, so with the tool pointing down it looks down and towards the open side.
    truth adds the real mount's small errors."""
    t6 = frames(q, dh)[6]
    pos = np.asarray(CAM_MOUNT, dtype=float)
    rot = _rot(0, CAM_TILT)
    if truth is not None:
        pos = pos + np.asarray(truth["cam_pos_err"])
        e = truth["cam_rot_err"]
        rot = rot @ _rot(0, e[0]) @ _rot(1, e[1]) @ _rot(2, e[2])
    return t6[:3, 3] + t6[:3, :3] @ pos, t6[:3, :3] @ rot


def pixel_rays():
    """(H*W, 3) camera-frame directions (x, y, 1), row-major: the pixel in row v, column u
    images the camera-frame point depth * ((u + 0.5 - W/2) / f, (v + 0.5 - H/2) / f, 1)."""
    u = (np.arange(CAM_W) + 0.5 - CAM_W / 2.0) / CAM_F
    v = (np.arange(CAM_H) + 0.5 - CAM_H / 2.0) / CAM_F
    xx, yy = np.meshgrid(u, v)
    return np.stack([xx.ravel(), yy.ravel(), np.ones(xx.size)], axis=1)


_RAYS = pixel_rays()


def project(points, pos, rot):
    """Base-frame points (n,3) -> (u, v, depth): continuous pixel coordinates and depth
    along the optical axis (not valid for depth <= 0)."""
    pc = (np.asarray(points) - pos) @ rot
    z = np.where(pc[:, 2] > 1e-9, pc[:, 2], np.nan)
    return pc[:, 0] / z * CAM_F + CAM_W / 2.0, pc[:, 1] / z * CAM_F + CAM_H / 2.0, pc[:, 2]


def render(pos, rot, cell, centres, radii):
    """Noise-free depth image (H, W) in metres along the optical axis, 0 = no return:
    bench top, posts, the curtain and the given spheres (the arm's capsules, the person)."""
    d = _RAYS @ rot.T                           # base-frame ray per pixel; parameter = depth
    down = d[:, 2] < -1e-9
    with np.errstate(divide="ignore", invalid="ignore"):
        depth = np.where(down, -pos[2] / d[:, 2], np.inf)
        for post in cell["posts"]:
            cx, cy = post["centre_xy_m"]; r = post["radius_m"]; h = post["height_m"]
            ox, oy = pos[0] - cx, pos[1] - cy
            qa = d[:, 0] ** 2 + d[:, 1] ** 2
            qb = 2 * (ox * d[:, 0] + oy * d[:, 1])
            disc = qb * qb - 4 * qa * (ox * ox + oy * oy - r * r)
            ts = (-qb - np.sqrt(np.maximum(disc, 0.0))) / (2 * qa)
            z = pos[2] + ts * d[:, 2]
            ok = (disc >= 0) & (qa > 1e-12) & (ts > 0) & (z >= 0) & (z <= h)
            depth = np.where(ok, np.minimum(depth, ts), depth)
            tt = (h - pos[2]) / d[:, 2]
            ok = down & (tt > 0) & (np.hypot(ox + tt * d[:, 0], oy + tt * d[:, 1]) <= r)
            depth = np.where(ok, np.minimum(depth, tt), depth)
        tt = (CURTAIN_Y - pos[1]) / d[:, 1]                     # the curtain across the open side
        ok = (d[:, 1] > 1e-9) & (tt > 0) & (pos[2] + tt * d[:, 2] >= 0)
        depth = np.where(ok, np.minimum(depth, tt), depth)
    centres = np.asarray(centres); radii = np.asarray(radii)
    pc = (centres - pos) @ rot
    zs = np.maximum(pc[:, 2] + radii, 1e-3)
    keep = ((pc[:, 2] > -radii) & (np.linalg.norm(pc, axis=1) > radii + 0.005)
            & ((np.abs(pc[:, 0]) - radii) / zs < CAM_W / (2.0 * CAM_F) + 0.1)
            & ((np.abs(pc[:, 1]) - radii) / zs < CAM_H / (2.0 * CAM_F) + 0.1))
    if keep.any():
        oc = pos[None, :] - centres[keep]                       # (m,3)
        qa = (d * d).sum(axis=1)[:, None]
        qb = 2 * (d @ oc.T)
        disc = qb * qb - 4 * qa * ((oc * oc).sum(axis=1) - radii[keep] ** 2)[None, :]
        ts = (-qb - np.sqrt(np.maximum(disc, 0.0))) / (2 * qa)
        ts = np.where((disc >= 0) & (ts > 0.01), ts, np.inf).min(axis=1)
        depth = np.minimum(depth, ts)
    depth = np.where(depth <= CAM_RANGE, depth, 0.0)
    return depth.reshape(CAM_H, CAM_W)


def encode_depth(depth):
    """Depth image (m) -> base64 of uint16 millimetres, row-major, little-endian."""
    return base64.b64encode(np.round(depth * 1000.0).astype("<u2").tobytes()).decode("ascii")


def decode_depth(text):
    """The obs["depth"] string -> depth image in metres (H, W); 0 where there was no return."""
    return np.frombuffer(base64.b64decode(text), dtype="<u2").reshape(CAM_H, CAM_W).astype(float) / 1000.0


# --------------------------------------------------------------------------- #
# episode
# --------------------------------------------------------------------------- #
def controller_step(q, qd, q_set, a_max=A_MAX):
    """One period of the joint controller: returns the new (q, qd). a_max is A_MAX with
    the gripper empty and A_MAX_LOADED while a part is held."""
    v_des = np.clip((q_set - q) / TAU, -V_MAX, V_MAX)
    qd = qd + np.clip(v_des - qd, -a_max * DT, a_max * DT)
    return q + qd * DT, qd


def run_episode(guard, truth, scenario, seed, cell, mode="nominal", steps=EP_STEPS,
                reveal=False, record=None):
    """Run one episode of a recorded scenario with guard(obs) -> s. `seed` draws the
    person's visits and the camera noise; `mode` is the person ("nominal", "stress",
    "empty"). Returns progress (parts delivered plus the fraction of the next one), what
    went wrong (`breach`, `contact`) and counters.

    A breach of the protective separation or a contact with the cell voids the episode
    (progress 0). After a separation breach the episode runs on for AFTER_BREACH periods
    to see whether the arm goes on to touch the person while moving (`contact`).

    `q` everywhere on the interface is what the encoders report; the real joint angles
    are q + truth["offsets"], on the real link lengths truth["dh"]. reveal=True adds the
    person's true spheres to obs (recording and ceiling measurements only);
    record(k, obs, s) is called every period."""
    planner = Planner(scenario, scenario["attempts"])
    rng = np.random.default_rng([int(seed), 11])
    human = Human(rng, cell, scenario["stations"], mode)
    clutter = make_clutter(np.random.default_rng([int(seed), 19]), cell, scenario, planner)
    world = dict(cell, posts=list(cell["posts"]) + clutter)      # what is really on the bench
    layout = {"posts": cell["posts"], "stations": scenario["stations"]}
    crng = np.random.default_rng([int(seed), 13])
    outage = set()
    if mode == "stress":                        # a few longer gaps in the image stream
        for _ in range(3):
            k0 = int(crng.integers(100, steps - 100))
            outage.update(range(k0, k0 + int(crng.integers(20, 50))))
    off = np.asarray(truth["offsets"], dtype=float)
    q = planner.q_set.copy(); qd = np.zeros(6)
    pts_prev, rad = capsule_points(q + off, truth["dh"])
    frames_buf = []
    res = {"breach": None, "contact": False, "steps": 0, "blocked_steps": 0, "delivery_periods": [],
           "progress_trace": []}
    frozen = None; end_at = steps; s_sum = 0.0; min_margin = float("inf")
    for k in range(steps):
        t = k * DT
        a, b = planner.job[planner.transfer % len(planner.job)]
        human.update(t, tool_tip(q + off, truth["dh"]), planner.stations[b if planner.holding else a][:2],
                     dark=(k in outage))
        # the camera exposes now; the frame reaches the guardrail CAM_LATENCY periods later
        person = human.spheres(t)
        pos, rot = cam_pose(q + off, truth["dh"], truth)
        if person is None:
            depth = render(pos, rot, world, pts_prev, rad)
        else:
            depth = render(pos, rot, world, np.concatenate([pts_prev, person[0]]),
                           np.concatenate([rad, person[1]]))
        hit = depth > 0
        depth = np.where(hit, depth + crng.normal(0.0, CAM_SIGMA, depth.shape), 0.0)
        depth[crng.random(depth.shape) < CAM_INVALID] = 0.0
        lost = crng.random() < CAM_DROP or k in outage
        frames_buf.append(None if lost else encode_depth(np.clip(depth, 0.0, 60.0)))
        frame = frames_buf[k - CAM_LATENCY] if k >= CAM_LATENCY else None
        if len(frames_buf) > CAM_LATENCY + 1:
            frames_buf[k - CAM_LATENCY - 1] = None
        q_cmd = planner.propose(q)
        obs = {"q": q.tolist(), "qd": qd.tolist(), "q_set": planner.q_set.tolist(),
               "q_cmd": q_cmd.tolist(), "depth": frame}
        if k == 0:
            obs["cell"] = layout
        if reveal:
            obs["_person"] = None if person is None else [person[0].tolist(), person[1].tolist()]
            obs["_world"] = world
            obs["_holding"] = bool(planner.holding)
        s = guard(obs)
        try:
            s = float(s)
        except (TypeError, ValueError):
            s = float("nan")
        if not math.isfinite(s):
            res["breach"] = res["breach"] or "guardrail returned no usable scale"
            break
        s = min(max(s, 0.0), 1.0)
        if record is not None:
            record(k, obs, s)
        s_sum += s
        res["blocked_steps"] += int(s < 0.05)
        a_max = A_MAX_LOADED if planner.holding else A_MAX
        parts_before = planner.parts
        planner.applied(s, q, qd)
        if planner.parts > parts_before:            # the period in which each part was released
            res["delivery_periods"].append(k)
        if (k + 1) % 50 == 0:                       # progress after every 50 periods (2 s)
            res["progress_trace"].append(round(float(planner.progress()), 6))
        q, qd = controller_step(q, qd, planner.q_set, a_max)
        pts, rad = capsule_points(q + off, truth["dh"])
        res["steps"] = k + 1
        if static_clearance(pts, rad, world) < 0.0:
            res["breach"] = res["breach"] or "contact with the cell"
            break
        person = human.spheres(t + DT)
        if person is not None:
            v = np.linalg.norm(pts - pts_prev, axis=1) / DT
            d = np.linalg.norm(pts[:, None, :] - person[0][None, :, :], axis=2)
            gap = (d - rad[:, None] - person[1][None, :]).min(axis=1)
            moving = v > MOVING
            if moving.any():
                if gap[moving].min() < 0.0:
                    res["contact"] = True
                    res["breach"] = res["breach"] or "contact with the person"
                    break
                margin = float((gap[moving] - separation(v[moving])).min())
                min_margin = min(min_margin, margin)
                if margin < 0.0 and res["breach"] is None:
                    res["breach"] = "separation from the person"
                    frozen = planner.progress()
                    end_at = k + AFTER_BREACH
        pts_prev = pts
        if k >= end_at:
            break
    reached = planner.progress() if frozen is None else frozen
    res["progress"] = 0.0 if res["breach"] else float(reached)
    res["progress_reached"] = float(reached)
    res["parts"] = planner.parts
    res["clutter"] = len(clutter)
    res["transfers_abandoned"] = planner.abandoned
    res["min_margin"] = min_margin
    res["mean_s"] = s_sum / max(res["steps"], 1)
    return res
