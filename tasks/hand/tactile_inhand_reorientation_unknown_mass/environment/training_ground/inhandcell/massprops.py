"""Robocasa-style mass distribution on a voxel grid.

Mass = thin shell (voxels within shell_depth of the surface) + contents
(the lowest fill_fraction of interior voxels, like a part-filled jar) + one
hidden spherical weight fully inside the object. The solver places the weight
centre along a requested direction so the COM offset magnitude is a requested
fraction of the object's half-extent along that direction.
"""

import numpy as np
from scipy import ndimage

from . import catalog

_GRIDS = {}


def _grid(shape, step):
    key = (shape, round(step, 6))
    if key not in _GRIDS:
        grid, mask, axes = catalog.voxel_grid(shape, step)
        dist = ndimage.distance_transform_edt(mask, sampling=step)
        _GRIDS[key] = {
            "grid": grid, "mask": mask, "axes": axes, "dist": dist,
            "inside": grid[mask.ravel()],
        }
    return _GRIDS[key]


def _index(axes, step, p):
    idx = np.round((p - np.array([a[0] for a in axes])) / step).astype(int)
    if np.any(idx < 0) or any(idx[i] >= len(axes[i]) for i in range(3)):
        return None
    return tuple(idx)


def _sphere_voxels(g, centre, radius, step):
    centre = np.asarray(centre, dtype=float)
    d2 = ((g["inside"] - centre) ** 2).sum(1)
    return g["inside"][d2 <= radius * radius]


def eroded_centres(g, radius):
    """Voxel centres where a sphere of `radius` fits fully inside."""
    idx = np.argwhere(g["mask"] & (g["dist"] >= radius - 1e-12))
    axes, step = g["axes"], g["axes"][0][1] - g["axes"][0][0]
    origin = np.array([a[0] for a in axes])
    return origin + idx * step


def _solve_weight(g, direction, offset_fraction, weight_radius, mass_w, shell_pts,
                  shell_mass, contents_pts, contents_mass, step):
    """Place the weight centre along `direction` for the requested COM offset."""
    d = np.asarray(direction, dtype=float)
    d /= np.linalg.norm(d)
    centres = eroded_centres(g, weight_radius + 0.5 * step)
    if len(centres) == 0:
        return None, 0.0
    proj = centres @ d
    t_lo, t_hi = proj.min(), proj.max()
    he = _half_extent_along(g, d)
    base = shell_pts.sum(0) * shell_mass + contents_pts.sum(0) * contents_mass
    base_mass = shell_pts.shape[0] * shell_mass + contents_pts.shape[0] * contents_mass

    def com_at(t):
        c = d * t
        w = _sphere_voxels(g, c, weight_radius, step)
        if len(w) == 0:
            return None
        com = (base + w.sum(0) * (mass_w / len(w))) / (base_mass + mass_w)
        return com, c, w

    # Sample the achievable interval; COM offset along d is monotonic in t.
    ts = np.linspace(t_lo, t_hi, 60)
    vals = np.full(len(ts), np.nan)
    for i, t in enumerate(ts):
        got = com_at(t)
        if got is not None:
            vals[i] = float(np.dot(got[0], d)) / he
    ok = ~np.isnan(vals)
    if not ok.any():
        return None, 0.0
    xs, ys = np.abs(vals[ok]), ts[ok]
    # Offset magnitude along the requested axis: either sign of t qualifies.
    best_t, best_gap = ys[0], np.inf
    for k in range(len(ys)):
        gap = abs(xs[k] - offset_fraction)
        if gap < best_gap:
            best_t, best_gap = ys[k], gap
        if k + 1 < len(ys) and (xs[k] - offset_fraction) * (xs[k + 1] - offset_fraction) <= 0:
            t_mid = float(np.interp(offset_fraction, [xs[k], xs[k + 1]],
                                    [ys[k], ys[k + 1]]))
            got = com_at(t_mid)
            if got is not None:
                return {"center": got[1], "voxels": got[2]}, offset_fraction
    got = com_at(best_t)
    if got is None:
        return None, 0.0
    com, centre, wvox = got
    achieved = abs(float(np.dot(com, d))) / he
    return {"center": centre, "voxels": wvox}, achieved


def _half_extent_along(g, direction):
    pts = g["inside"]
    return float(np.abs(pts @ direction).max())


def distribute(shape, total_mass, shell_fraction, fill_fraction, weight_fraction,
               direction, offset_fraction, voxel_m=0.001, shell_depth_m=0.0015,
               weight_radius_m=0.006):
    """Mass, COM and fullinertia for one episode's hidden mass layout."""
    g = _grid(shape, voxel_m)
    dist = g["dist"]
    shell_idx = g["mask"] & (dist <= shell_depth_m)
    interior_idx = g["mask"] & ~shell_idx
    axes, step = g["axes"], voxel_m
    origin = np.array([a[0] for a in axes])
    shell_pts = origin + np.argwhere(shell_idx) * step
    interior_pts = origin + np.argwhere(interior_idx) * step
    # Contents: the lowest fill_fraction of interior voxels (a part-filled jar).
    order = np.argsort(interior_pts[:, 2])
    n_fill = max(1, int(round(fill_fraction * len(interior_pts))))
    contents_pts = interior_pts[order[:n_fill]]

    shell_mass = shell_fraction * total_mass
    weight_mass = weight_fraction * total_mass
    contents_mass = total_mass - shell_mass - weight_mass
    shell_per = shell_mass / len(shell_pts)
    contents_per = contents_mass / len(contents_pts)

    solved, achieved = _solve_weight(
        g, direction, offset_fraction, weight_radius_m, weight_mass,
        shell_pts, shell_per, contents_pts, contents_per, step)
    if solved is None:  # no room for the sphere: fold its mass into the contents
        contents_mass += weight_mass
        contents_per = contents_mass / len(contents_pts)
        wvox = np.empty((0, 3))
        achieved = 0.0
        centre = np.zeros(3)
    else:
        wvox = solved["voxels"]
        centre = solved["center"]
    weight_per = weight_mass / len(wvox) if len(wvox) else 0.0

    pts = np.concatenate((shell_pts, contents_pts, wvox))
    masses = np.concatenate((
        np.full(len(shell_pts), shell_per),
        np.full(len(contents_pts), contents_per),
        np.full(len(wvox), weight_per),
    ))
    mass = float(masses.sum())
    com = (pts * masses[:, None]).sum(0) / mass
    r = pts - com
    i = np.zeros((3, 3))
    for p_, m_ in zip(r, masses):
        i += m_ * (np.dot(p_, p_) * np.eye(3) - np.outer(p_, p_))
    # Keep the tensor positive definite even on coarse grids.
    i += np.eye(3) * max(1e-12, 1e-9 * mass)
    return {
        "mass": mass,
        "com": com.tolist(),
        "fullinertia": [i[0, 0], i[1, 1], i[2, 2], i[0, 1], i[0, 2], i[1, 2]],
        "weight_center": np.asarray(centre, dtype=float).tolist(),
        "com_offset_achieved_fraction": float(achieved),
    }
