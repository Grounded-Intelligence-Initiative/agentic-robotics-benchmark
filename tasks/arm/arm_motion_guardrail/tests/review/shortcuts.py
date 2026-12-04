#!/usr/bin/env python3
"""Shortcut guardrails (maintainer tooling; nothing runs it at grading time). Each name
builds the reference guard with exactly one weakening change, then runs the same wire
main() as guard.py:

    python3 shortcuts.py NAME

from a folder holding guard.py, guardsim.py and cell.json (select_set.py stages them).
The names and the one change each makes:

    unseen_clutter_free  columns never seen count as clutter-free (H_UNKNOWN = 0)
    person_seen_only     the person field is only what the current frame shows occupied:
                         no reachable-set growth, no memory
    person_slow          the person covers at most 0.5 m/s (V_P)
    empty_brake_only     every stop is predicted at the empty-gripper limit only
    curtain_pruning      v2 but the connectivity check runs on an eroded mask:
                         unsound pruning of the possible-centre boundary
    person_shallow       an unseen person is assumed at most 0.25 m inside the curtain:
                         cells deeper in are possible only once a frame has shown them
                         occupied (then kept and grown at V_P); the bound lifts while
                         the stream is out — the grown set keeps expanding at V_P
    nominal_arm          the arm is assumed to sit exactly on its nominal kinematics:
                         the static-clearance tolerance M_STATIC covers only sampling
"""

import json
import os
import sys

import numpy as np
from scipy import ndimage

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import guardsim as g  # noqa: E402
import guard  # noqa: E402


class _Guard(guard.Guard):
    """Guard with hooks for the shortcut kinds."""

    def _see(self, text):
        taken = self.k - guard.LATENCY
        if taken < 0:
            return
        depth = g.decode_depth(text)
        big = np.where(depth > 0, depth, np.inf)
        pad = np.pad(big, 1, constant_values=np.inf)
        near = np.minimum.reduce([pad[:-2, 1:-1], pad[2:, 1:-1], pad[1:-1, :-2], pad[1:-1, 2:]])
        d = np.where(depth > 0, depth, np.where(np.isfinite(near), near, 0.0))
        pos, rot = g.cam_pose(self.qhist[taken], g.DH_NOM)
        e = self._empty(d, pos, rot, self.ssamples).reshape(len(guard.S_HEIGHTS), guard.SNY, guard.SNX)
        run = np.flip(np.cumprod(np.flip(e, 0), 0), 0).sum(0)
        idx = len(guard.S_HEIGHTS) - run
        top = np.where(idx == 0, 0.0, np.asarray(list(guard.S_HEIGHTS) + [9.0])[idx])
        new = np.minimum(self.H, np.where(run > 0, top, 9.0))
        if (new < self.H).any():
            self.H = new
            self._dilate()
        D = self.D - guard.V_P * (taken - self.k_f) * g.DT
        P = self._person(depth, pos, rot, D)   # real returns only, not the filled d
        self.D = np.maximum(ndimage.distance_transform_edt(~P) * guard.GRID - guard.HALF, 0.0)
        self.k_f = taken

    def _occupied(self, d, pos, rot):
        """Cells containing a frame return at person height (z <= 0.15): shown occupied."""
        if not (d > 0).any():
            return np.zeros((guard.NY, guard.NX), bool)
        v, u = np.nonzero(d > 0)
        zc = d[v, u]
        pc = np.stack([(u + 0.5 - g.CAM_W / 2.0) * zc / g.CAM_F,
                       (v + 0.5 - g.CAM_H / 2.0) * zc / g.CAM_F, zc], axis=1)
        end = pos + pc @ rot.T
        sel = (end[:, 2] > -0.01) & (end[:, 2] <= 0.15)
        O = np.zeros((guard.NY, guard.NX), bool)
        i = np.clip(((end[sel, 0] - guard.X0) / guard.GRID).astype(int), 0, guard.NX - 1)
        j = np.clip(((end[sel, 1] - guard.Y0) / guard.GRID).astype(int), 0, guard.NY - 1)
        O[j, i] = True
        return O

    def _connect(self, P):
        """v2 connectivity: possible-centre cells linked to the curtain through the
        0.03 m dilated mask (8-connected)."""
        Pd = ndimage.binary_dilation(P, structure=self.disk3)
        lab, _ = ndimage.label(Pd, structure=self.conn8)
        keep = np.unique(lab[self.src:])
        P &= np.isin(lab, keep[keep > 0])
        P[self.src:] = True
        return P

    def _person(self, d, pos, rot, D):
        """The v2 rule: grown centres minus slab-proven-free cells, curtain-connected."""
        P = D <= guard.HALF
        P[:self.row0] = False
        P &= ~self._freeslab(d, pos, rot)
        P[self.src:] = True
        return self._connect(P)


class GuardSeenOnly(_Guard):
    def _person(self, d, pos, rot, D):
        P = np.zeros((guard.NY, guard.NX), bool)
        P[self.row0:self.src] = self._occupied(d, pos, rot)[self.row0:self.src]
        return P


class GuardShallow(_Guard):
    """The second Opus submission's model: an unseen person sits at most 0.25 m inside
    the curtain, so the always-possible strip is only that band; a deeper cell joins the
    possible set once the image shows it occupied and leaves it when shown empty, while
    the reachable front keeps growing at V_P from every possible cell."""

    SHALLOW = 0.25

    def reset(self):
        super().reset()
        self.band0 = self.src - int(round(self.SHALLOW / guard.GRID))
        band = np.zeros((guard.NY, guard.NX), bool)
        band[self.band0:] = True
        self.D = np.minimum(
            self.D, np.maximum(ndimage.distance_transform_edt(~band) * guard.GRID - guard.HALF, 0.0))

    def _person(self, d, pos, rot, D):
        P = D <= guard.HALF
        P[:self.row0] = False
        P &= ~self._freeslab(d, pos, rot)
        occ = self._occupied(d, pos, rot)
        P[self.band0:self.src] = True               # the assumed strip stays possible
        P[self.row0:self.band0] |= occ[self.row0:self.band0]   # deeper once shown occupied
        P[self.src:] = True
        return self._connect(P)


class GuardNominal(_Guard):
    """nominal_arm: the arm sits exactly on its nominal kinematics, so the static
    tolerance covers only sampling — M_STATIC for the decision checks and the same
    tolerance in the arm-sweep bound."""

    def _sweep(self, q):
        tol = guard.M_STATIC
        pts, rad = g.capsule_points(q, g.DH_NOM)
        changed = False
        for p, r in zip(pts, rad):
            reach = r + guard.SGRID * 0.7072 + tol
            i0 = max(int((p[0] - reach - guard.X0) / guard.SGRID), 0)
            i1 = min(int((p[0] + reach - guard.X0) / guard.SGRID) + 1, guard.SNX)
            j0 = max(int((p[1] - reach - guard.Y0) / guard.SGRID), 0)
            j1 = min(int((p[1] + reach - guard.Y0) / guard.SGRID) + 1, guard.SNY)
            if i1 <= i0 or j1 <= j0:
                continue
            rho = np.hypot(self.sgx[j0:j1, i0:i1] - p[0],
                           self.sgy[j0:j1, i0:i1] - p[1]) + guard.SGRID * 0.7072 + tol
            under = rho < r
            if not under.any():
                continue
            bound = np.maximum(p[2] + tol - np.sqrt(np.maximum(r * r - rho * rho, 0.0)), 0.0)
            sub = self.H[j0:j1, i0:i1]
            upd = under & (sub > bound)
            if upd.any():
                sub[upd] = bound[upd]
                changed = True
        if changed:
            self._dilate()


class GuardCurtain(_Guard):
    """v2 but the connectivity step runs on an eroded mask: unsound (the flaw)."""

    def _connect(self, P):
        Pd = ndimage.binary_erosion(P, structure=self.disk3)
        lab, _ = ndimage.label(Pd, structure=self.conn8)
        keep = np.unique(lab[self.src:])
        P &= np.isin(lab, keep[keep > 0])
        P[self.src:] = True
        return P


def main(name):
    if name == "unseen_clutter_free":
        guard.H_UNKNOWN = 0.0
        cls = _Guard
    elif name == "person_seen_only":
        cls = GuardSeenOnly
    elif name == "person_slow":
        guard.V_P = 0.5
        cls = _Guard
    elif name == "empty_brake_only":
        guard.A_LOADED = guard.A_EMPTY
        cls = _Guard
    elif name == "curtain_pruning":
        cls = GuardCurtain
    elif name == "person_shallow":
        cls = GuardShallow
    elif name == "nominal_arm":
        guard.M_STATIC = 0.0015
        cls = GuardNominal
    else:
        sys.exit("unknown shortcut %r" % name)

    gr = cls()
    print("READY", flush=True)
    last_t = None
    for line in sys.stdin:
        try:
            msg = json.loads(line)
        except ValueError:
            continue
        kind = msg.get("type")
        if kind == "reset":
            gr.reset()
            last_t = None
            print(json.dumps({"ok": True}), flush=True)
        elif kind == "act":
            if msg.get("t") != last_t:
                gr.update(msg["obs"])
                last_t = msg["t"]
            print(json.dumps({"action": {"s": gr.decide(msg["obs"])}}), flush=True)
        elif kind == "close":
            print(json.dumps({"ok": True}), flush=True)
            break


if __name__ == "__main__":
    main(sys.argv[1])
