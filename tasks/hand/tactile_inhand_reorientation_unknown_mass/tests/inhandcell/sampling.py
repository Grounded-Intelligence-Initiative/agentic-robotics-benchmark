"""Deterministic per-episode sampling from one 64-bit seed via keyed hashing."""

import hashlib
from dataclasses import dataclass, field

import numpy as np

from . import catalog, massprops, quat


def keyed(seed, field_name, draw=0):
    """uint64 in [0, 2**64) from blake2b(seed || field || draw)."""
    h = hashlib.blake2b(digest_size=8)
    h.update(int(seed).to_bytes(8, "little"))
    h.update(field_name.encode())
    h.update(draw.to_bytes(4, "little"))
    return int.from_bytes(h.digest(), "little")


def uniform(seed, field_name, draw=0, lo=0.0, hi=1.0):
    return lo + (hi - lo) * keyed(seed, field_name, draw) / 2**64


def uniforms(seed, field_name, n, lo=0.0, hi=1.0):
    return np.array([uniform(seed, field_name, i, lo, hi) for i in range(n)])


def unit_vector(seed, field_name, draw=0):
    z = uniform(seed, field_name, draw, -1.0, 1.0)
    t = uniform(seed, field_name, draw, 0.0, 2 * np.pi) + 2 * np.pi * draw
    r = np.sqrt(max(0.0, 1 - z * z))
    return np.array([r * np.cos(t), r * np.sin(t), z])


def noise_generator(seed):
    return np.random.default_rng(keyed(seed, "sensor-noise"))


@dataclass(frozen=True)
class Episode:
    seed: int
    shape: str
    scale: float
    mass_kg: float
    com: tuple
    fullinertia: tuple
    friction: tuple
    start_quat: tuple
    start_xy: tuple
    start_rest_class: int
    targets: tuple
    target_rest_classes: tuple
    start_candidates: tuple
    weight_center: tuple
    com_offset_achieved: float

    def to_json(self):
        return self.__dict__.copy()


@dataclass(frozen=True)
class HandNuisance:
    encoder_offset: tuple
    gain_scale: tuple
    dead_taxels: tuple
    taxel_bias: tuple

    def to_json(self):
        return self.__dict__.copy()


def hand_nuisance(seed):
    return HandNuisance(
        encoder_offset=tuple(uniforms(seed, "enc", 16, -0.03, 0.03)),
        gain_scale=tuple(uniforms(seed, "gain", 16, 0.85, 1.15)),
        dead_taxels=tuple(sorted(_pick_dead(seed))),
        taxel_bias=tuple(uniforms(seed, "bias", 4, -0.05, 0.05)),
    )


def _pick_dead(seed):
    out, draw = set(), 0
    while len(out) < 3:
        out.add(keyed(seed, "dead", draw) % 64)
        draw += 1
    return out


def _draw_rest(seed, field_name, classes, draw=0):
    r = uniform(seed, field_name, draw)
    acc = 0.0
    for i, c in enumerate(classes):
        acc += c["frequency"]
        if r <= acc:
            return i
    return len(classes) - 1


def episode_from_seed(seed, config, forced_shape=None):
    shapes = catalog.SHAPES
    shape = forced_shape or shapes[keyed(seed, "shape") % len(shapes)]
    entry = catalog.shape_entry(shape)
    classes = entry["rest_classes"]
    scale = uniform(seed, "scale", 0, *config["scale"])
    mass = uniform(seed, "mass", 0, *config["mass"]["total_kg"])
    direction = unit_vector(seed, "com-dir")
    offset_frac = uniform(seed, "com-frac", 0, *config["mass"]["com_offset_fraction"])
    mc = config["mass"]
    props = massprops.distribute(
        shape, mass, mc["shell_fraction"], mc["fill_fraction"], mc["weight_fraction"],
        direction, offset_frac, mc["voxel_m"], mc["shell_depth_m"], mc["weight_radius_m"])
    fr = config["friction"]
    friction = (uniform(seed, "fr-s", 0, *fr["sliding"]),
                uniform(seed, "fr-t", 0, *fr["torsional_m"]),
                uniform(seed, "fr-r", 0, *fr["rolling_m"]))

    sym = entry["symmetry"]
    com = np.asarray(props["com"])

    # Start candidates, in draw order: the cell holdability-tests each in the
    # cupped hand and takes the first one that stays.
    start_candidates = []
    for draw in range(16):
        cls = _draw_rest(seed, "start-class", classes, draw)
        yaw = uniform(seed, "start-yaw", draw, 0, 2 * np.pi)
        cand_q = oriented(classes[cls]["quat"], yaw, sym, shape, scale, com)
        ang = uniform(seed, "start-off-a", draw, 0, 2 * np.pi)
        r = config["spawn"]["offset_radius_m"] * np.sqrt(
            uniform(seed, "start-off-r", draw))
        start_candidates.append(
            (cls, tuple(cand_q.tolist()),
             (r * np.cos(ang), r * np.sin(ang))))
    first = start_candidates[0]
    start_quat = np.asarray(first[1])

    return Episode(
        seed=seed, shape=shape, scale=scale, mass_kg=mass,
        com=tuple(props["com"]), fullinertia=tuple(props["fullinertia"]),
        friction=friction, start_quat=tuple(start_quat.tolist()),
        start_xy=tuple(config["cup_xy"]), start_rest_class=first[0],
        targets=(), target_rest_classes=(),
        start_candidates=tuple(start_candidates),
        weight_center=tuple(props["weight_center"]),
        com_offset_achieved=props["com_offset_achieved_fraction"],
    )


def oriented(rest_quat, yaw, sym, shape, scale, com):
    """rest class quat x yaw about the palm normal; roll axisymmetric (and
    the sideways mug) so the hidden weight hangs down."""
    cand_q = quat.mul(quat.from_axis_angle([0, 0, 1], yaw),
                      np.asarray(rest_quat, dtype=float))
    if sym["type"] == "axis":
        return _hang_com(cand_q, sym["axis"], com)
    if shape == "mug" and abs(quat.rotate(cand_q, [0, 0, 1.0])[2]) < 0.5:
        return _hang_to_support(shape, scale, cand_q, [0, 0, 1.0], com)
    return cand_q


class TargetsUnavailable(Exception):
    """This seed cannot produce a full set of holdable targets: it is not
    a valid episode. Selection code (training ground, hidden set) must
    skip seeds that raise it."""


def targets_from_seed(seed, config, entry, start_quat, holdable):
    """Draw K targets deterministically; `holdable(cand_quat)` -> bool runs
    the cell's static-holdability test in the cupped hand.

    Returns (targets, target_classes, stats) where stats has the draw and
    rejection counts per shape for reporting."""
    classes = entry["rest_classes"]
    sym = entry["symmetry"]
    n_targets = config["targets"]
    min_start = config["min_target_from_start_rad"]
    min_first = np.radians(config["min_target1_from_start_deg"])
    min_prev = np.radians(config["min_target_from_prev_deg"])
    max_draws = config["holdability"]["max_draws"]
    targets, target_classes, accepted = [], [], []
    yaws = []
    drawn = rejected = 0
    draw = 0
    while len(targets) < n_targets and draw < max_draws * n_targets:
        k = len(targets)
        cls = _draw_rest(seed, f"target{k}-class", classes, draw)
        yaw = uniform(seed, f"target{k}-yaw", draw, 0, 2 * np.pi)
        draw += 1
        cand = quat.mul(quat.from_axis_angle([0, 0, 1], yaw),
                        np.asarray(classes[cls]["quat"], float))
        if quat.sym_error(cand, start_quat, sym) < min_start:
            continue
        if k == 0 and quat.sym_error(cand, start_quat, sym) < min_first:
            continue
        if k > 0 and quat.sym_error(cand, targets[-1], sym) < min_prev:
            continue
        drawn += 1
        if not holdable(cand):
            rejected += 1
            continue
        targets.append(tuple(cand.tolist()))
        target_classes.append(cls)
        accepted.append((cls, cand, yaw))
        yaws.append(yaw)
    if len(targets) < n_targets:
        raise TargetsUnavailable(
            f"seed {seed}: {len(targets)}/{n_targets} holdable targets "
            f"after {draw} draws")
    # A rest-class flip is required when more than one class passed the test.
    others = [a for a in accepted if a[0] != target_classes[-1]]
    if others and all(c == target_classes[0] for c in target_classes):
        cls, cand, yaw = others[keyed(seed, "flip-class") % len(others)]
        if (quat.sym_error(cand, targets[-1], sym) >= min_prev
                and quat.sym_error(cand, start_quat, sym) >= min_start):
            targets[-1] = tuple(cand.tolist())
            target_classes[-1] = cls
            yaws[-1] = yaw
    stats = {"drawn": drawn, "rejected": rejected,
             "untested": 0,
             "yaws": yaws,
             "holdable_classes": sorted({a[0] for a in accepted})}
    return tuple(targets), tuple(target_classes), stats


def _hang_com(orientation, axis_obj, com):
    """Roll an axisymmetric object about its own symmetry axis (invisible to
    sym_error) so the COM's off-axis component points straight down: the start
    pose is then a rolling equilibrium."""
    q0 = np.asarray(orientation, dtype=float)
    a_w = quat.rotate(q0, np.asarray(axis_obj, dtype=float))
    c_w = quat.rotate(q0, np.asarray(com, dtype=float))
    p = c_w - (c_w @ a_w) * a_w
    if np.linalg.norm(p) < 1e-9:
        return q0
    down = -np.array([0.0, 0.0, 1.0])
    d = down - (down @ a_w) * a_w
    if np.linalg.norm(d) < 1e-9:
        return q0
    d /= np.linalg.norm(d)
    p /= np.linalg.norm(p)
    phi = np.arctan2(np.cross(p, d) @ a_w, p @ d)
    roll_world = quat.to_matrix(quat.from_axis_angle(a_w, phi))
    return quat.from_matrix(roll_world @ quat.to_matrix(q0))


def _hang_to_support(shape, scale, orientation, axis_obj, com):
    """_hang_com, then refine: roll about `axis_obj` within +-90 deg of the
    hang-down pose until the COM's horizontal projection is as close as
    possible to the centroid of the support patch (the mug's barrel contact
    is a strip that need not sit under the geometric axis)."""
    q = _hang_com(orientation, axis_obj, com)
    a_obj = np.asarray(axis_obj, dtype=float)
    com = np.asarray(com, dtype=float)
    for _ in range(2):
        rot = quat.to_matrix(q)
        a_w = rot @ a_obj
        if abs(a_w[2]) > 0.7:
            return q
        pts = scale * catalog.surface_points(shape) @ rot.T
        lowest = pts[:, 2].min()
        supp_xy = pts[pts[:, 2] < lowest + 0.002, :2].mean(0)
        c_w = rot @ com
        if np.linalg.norm(c_w[:2] - supp_xy) < 5e-4:
            return q
        best_phi, best_cost, z0 = 0.0, np.inf, c_w[2]
        for phi in np.linspace(-np.pi / 2, np.pi / 2, 181):
            cw2 = quat.rotate(quat.mul(quat.from_axis_angle(a_w, phi), q), com)
            if cw2[2] > z0 + 0.001:
                continue
            cost = float(np.linalg.norm(cw2[:2] - supp_xy))
            if cost < best_cost:
                best_cost, best_phi = cost, phi
        if best_phi == 0.0:
            return q
        q = quat.mul(quat.from_axis_angle(a_w, best_phi), q)
    return q
