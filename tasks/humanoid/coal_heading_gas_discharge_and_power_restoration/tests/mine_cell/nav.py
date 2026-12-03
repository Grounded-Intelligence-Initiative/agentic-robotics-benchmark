"""The robot's navigation stack (a G1 deployed underground runs one on its lidar map of the district): `nav_goal
[x, y, yaw]` plans a path for the base on a 10 cm occupancy grid of the roadways and walks it.

The grid holds every collider the robot's body can meet between 3 cm and 1.7 m above the floor: the ribs, the pillars,
the door walls, the equipment (static, rasterised once), and the parts that move (the crosscut's door leaves, the
ejectors, ...) where they stand when the plan is made: a closed door is a wall, so a path through a doorway exists only
while its door is open. Obstacles are inflated by the robot's footprint: the base's centre never comes closer than
R_HARD to one, and keeps clear up to R_SOFT where it can (a cost); within ENDPOINT_FREE of the start and of the goal the
hard inflation does not block (a work stance may be closer than R_HARD). The path (A* on the grid, then shortcut to
straight segments) is followed with a look-ahead point whose line from the robot never passes closer to an obstacle
than the path itself does (less CUT_TOL; up to R_SOFT): the robot follows the path round a corner instead of cutting
it. The robot faces along the path, and walks sideways (its depth across the passage) where a segment's clearance is
less than NARROW. The arms and whatever the hands hold are NOT in the plan: tuck the arms (and stow the pole) before
walking.

The walk's bump stop (the base's collision detection): a contact of the robot's body (any link but the hands) above
BUMP_N for BUMP_TICKS ticks stops the walk at once (the base stops pushing, yields to the contact for BUMP_YIELD_S,
then holds where it is; status blocked, reason "bump"), e.g. a door that closed in front of the robot, or a
corner the body sweeps when a walk starts from a stance closer than R_HARD to an obstacle. It acts on nav goals only:
base_goal and base_velocity avoid nothing.

Status (get_state()["robot"]["nav"]): idle | moving | arrived | blocked (with "reason": "no_progress", no progress for
BLOCKED_S, or "bump") | no_path. A base_goal or base_velocity command cancels a running nav goal.
"""

from __future__ import annotations

import heapq
import math
import os

import mujoco
import numpy as np
from scipy import ndimage


RES = 0.10
R_HARD = 0.28
R_SOFT = 0.45
SOFT_W = 6.0
NARROW = 0.40
LOOKAHEAD = 0.80                 # m: with the base goal gain (1.2 /s) the robot walks ~0.9 m/s on open roadway
LOOKAHEAD_NARROW = 0.15       # in a narrow passage the look-ahead point stays close: corners are not cut
CUT_TOL = 0.05                # m: how much closer to an obstacle than the path the look-ahead line may pass
ARRIVE = (0.012, 0.03)
BLOCKED_S = 4.0
Z_BAND = (0.03, 1.70)
ENDPOINT_FREE = 0.30          # m around the start and the goal where the hard inflation does not block
BUMP_YIELD_S = 0.5            # s: after a bump the base yields (follows the contact's push), then holds
BUMP_N, BUMP_TICKS = 100.0, 10  # the bump stop: a body contact above BUMP_N for BUMP_TICKS ticks ends the walk (a
                               # brush is not a bump; a pushing base passes 150 N, the safety limit, within a few ticks)


def _wrap(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi


class Nav:
    def __init__(self, m, d, bounds, skip_prefixes=("g1/", "pole", "detector")):
        self.m, self.d = m, d
        (x0, x1), (y0, y1) = bounds
        self.ox, self.oy = x0, y0
        self.nx, self.ny = int(math.ceil((x1 - x0) / RES)) + 1, int(math.ceil((y1 - y0) / RES)) + 1
        self.static_g, self.dynamic_g = [], []
        for g in range(m.ngeom):
            if not (m.geom_contype[g] or m.geom_conaffinity[g]) or m.geom_type[g] == mujoco.mjtGeom.mjGEOM_PLANE:
                continue
            b = int(m.geom_bodyid[g])
            name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or ""
            if b == 0 and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_PLANE:
                continue
            if any(name.startswith(p) for p in skip_prefixes) or m.body_mocapid[b] >= 0:
                continue
            (self.dynamic_g if self._moves(b) else self.static_g).append(g)
        self.static_occ = self._raster(self.static_g)
        self.static_dist = ndimage.distance_transform_edt(~self.static_occ) * RES
        self.static_cost = 1.0 + SOFT_W * np.clip((R_SOFT - self.static_dist) / (R_SOFT - R_HARD), 0.0, 1.0)
        self.path = None
        self.narrow = None
        self.status = "idle"
        self.goal = None
        self.seg = 0
        self.headings = []
        self.best_progress = (0.0, 0.0)
        self.reason = None
        self._bumps = 0
        self.dist = None
        self.yield_until = None

    def _held(self, g):
        """A geom of a body the robot carries (a held or holstered tool): not an obstacle."""
        b = int(self.m.geom_bodyid[g])
        return not (self.m.geom_contype[g] or self.m.geom_conaffinity[g]) or (self.m.geom_contype[g] & 16)

    def _moves(self, b):
        m = self.m
        while b > 0:
            if m.body_jntnum[b] > 0 or m.body_mocapid[b] >= 0:
                return True
            b = int(m.body_parentid[b])
        return False

    # ------------------------------------------------------------------------------------------------ the grid
    def _cell(self, x, y):
        return int(round((x - self.ox) / RES)), int(round((y - self.oy) / RES))

    def _xy(self, i, j):
        return self.ox + i * RES, self.oy + j * RES

    def _raster(self, geoms, data=None):
        occ = np.zeros((self.nx, self.ny), dtype=bool)
        m, d = self.m, (self.d if data is None else data)
        corners = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], float)
        for g in geoms:
            c, h = m.geom_aabb[g][:3], m.geom_aabb[g][3:]
            R = d.geom_xmat[g].reshape(3, 3)
            pts = d.geom_xpos[g] + (c + corners * h) @ R.T
            lo, hi = pts.min(0), pts.max(0)
            if hi[2] < Z_BAND[0] or lo[2] > Z_BAND[1]:
                continue
            i0, j0 = self._cell(lo[0], lo[1])
            i1, j1 = self._cell(hi[0], hi[1])
            i0, j0, i1, j1 = max(i0, 0), max(j0, 0), min(i1, self.nx - 1), min(j1, self.ny - 1)
            if i1 >= i0 and j1 >= j0:
                occ[i0:i1 + 1, j0:j1 + 1] = True
        return occ

    def occupancy(self):
        return self.static_occ | self._raster(self.dynamic_g)

    # ------------------------------------------------------------------------------------------------ planning
    def plan(self, start, goal):
        """Waypoints [(x, y)] from start (x, y) to goal (x, y), or None."""
        dyn = [g for g in self.dynamic_g if not self._held(g)]
        if dyn:
            occ = self.static_occ | self._raster(dyn)
            dist = ndimage.distance_transform_edt(~occ) * RES
        else:
            occ = self.static_occ
            dist = self.static_dist
        si, sj = self._cell(*start)
        gi, gj = self._cell(*goal)
        if not (0 <= si < self.nx and 0 <= sj < self.ny and 0 <= gi < self.nx and 0 <= gj < self.ny):
            return None, dist
        if occ[gi, gj]:
            return None, dist
        near_end = np.zeros_like(occ)
        k = int(math.ceil(ENDPOINT_FREE / RES))
        for ci, cj in ((si, sj), (gi, gj)):
            a0, a1, b0, b1 = max(0, ci - k), min(self.nx, ci + k + 1), max(0, cj - k), min(self.ny, cj + k + 1)
            ii, jj = np.meshgrid(np.arange(a0, a1), np.arange(b0, b1), indexing="ij")
            near_end[a0:a1, b0:b1] |= np.hypot(ii - ci, jj - cj) * RES < ENDPOINT_FREE
        blocked = occ | ((dist < R_HARD) & ~near_end)
        cost = self.static_cost if not dyn else 1.0 + SOFT_W * np.clip((R_SOFT - dist) / (R_SOFT - R_HARD), 0.0, 1.0)
        steps = [(1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0), (1, 1, 1.4142), (1, -1, 1.4142),
                 (-1, 1, 1.4142), (-1, -1, 1.4142)]
        g_best = {(si, sj): 0.0}
        came = {}
        heap = [(0.0, 0.0, si, sj)]
        found = False
        while heap:
            f, gc, i, j = heapq.heappop(heap)
            if (i, j) == (gi, gj):
                found = True
                break
            if gc > g_best.get((i, j), 1e18) + 1e-9:
                continue
            for di, dj, w in steps:
                a, b = i + di, j + dj
                if a < 0 or b < 0 or a >= self.nx or b >= self.ny or blocked[a, b]:
                    continue
                ng = gc + w * cost[a, b]
                if ng < g_best.get((a, b), 1e18):
                    g_best[(a, b)] = ng
                    came[(a, b)] = (i, j)
                    heapq.heappush(heap, (ng + math.hypot(gi - a, gj - b), ng, a, b))
        if not found:
            return None, dist
        cells = [(gi, gj)]
        while cells[-1] != (si, sj):
            cells.append(came[cells[-1]])
        cells.reverse()
        # shortcut: the farthest cell in a straight line that keeps the hard clearance (or is near an end) and gives
        # up no clearance the searched path had (up to R_SOFT): a shortcut never cuts a corner closer to an obstacle
        ok = ~blocked
        cd = [float(dist[i, j]) for i, j in cells]
        pts = [cells[0]]
        k = 0
        while k < len(cells) - 1:
            best = k + 1
            for n in range(len(cells) - 1, k + 1, -1):
                need = min(min(cd[k:n + 1]), R_SOFT) - 0.5 * RES
                if self._line_ok(cells[k], cells[n], ok) and self._line_min(cells[k], cells[n], dist, near_end) >= need:
                    best = n
                    break
            pts.append(cells[best])
            k = best
        way = [self._xy(i, j) for i, j in pts]
        if len(way) < 2:                          # start and goal in one cell: one short segment
            return [tuple(start), tuple(goal)], dist
        way[0] = tuple(start)
        way[-1] = tuple(goal)
        return way, dist

    def _line_ok(self, a, b, ok):
        n = int(max(abs(b[0] - a[0]), abs(b[1] - a[1]))) + 1
        for t in np.linspace(0.0, 1.0, n + 1):
            i = int(round(a[0] + (b[0] - a[0]) * t))
            j = int(round(a[1] + (b[1] - a[1]) * t))
            if not ok[i, j]:
                return False
        return True

    def _line_min(self, a, b, dist, near_end):
        """The smallest clearance along a straight line of cells (cells near the start or the goal not counted)."""
        n = int(max(abs(b[0] - a[0]), abs(b[1] - a[1]))) + 1
        c = 1e9
        for t in np.linspace(0.0, 1.0, n + 1):
            i = int(round(a[0] + (b[0] - a[0]) * t))
            j = int(round(a[1] + (b[1] - a[1]) * t))
            if not near_end[i, j]:
                c = min(c, float(dist[i, j]))
        return c

    def _side_room(self, p, q, dist, sgn):
        """The clearance a little to one side (sgn +1: left of p -> q) along a segment."""
        h = math.atan2(q[1] - p[1], q[0] - p[0])
        ox, oy = -math.sin(h) * sgn * 0.15, math.cos(h) * sgn * 0.15
        return self._clearance((p[0] + ox, p[1] + oy), (q[0] + ox, q[1] + oy), dist)

    def _clearance(self, p, q, dist):
        n = max(2, int(math.hypot(q[0] - p[0], q[1] - p[1]) / RES) + 1)
        c = 1e9
        for t in np.linspace(0.0, 1.0, n):
            i, j = self._cell(p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t)
            if 0 <= i < self.nx and 0 <= j < self.ny:
                c = min(c, float(dist[i, j]))
        return c

    # ------------------------------------------------------------------------------------------------ following
    def start(self, goal, pose):
        """Plan from the robot's pose (x, y, yaw) to goal (x, y, yaw); returns a summary dict."""
        way, dist = self.plan((float(pose[0]), float(pose[1])), (float(goal[0]), float(goal[1])))
        self.goal = [float(v) for v in goal]
        if way is None:
            self.path, self.status = None, "no_path"
            return {"ok": False, "error": "no_path"}
        self.path = way
        self.dist = dist
        self.seg = 0
        self.headings = []
        self.narrow = [self._clearance(p, q, dist) < NARROW for p, q in zip(way[:-1], way[1:])]
        yaw = float(pose[2])
        for p, q in zip(way[:-1], way[1:]):
            h = math.atan2(q[1] - p[1], q[0] - p[0])
            if self._clearance(p, q, dist) < NARROW and math.hypot(q[0] - p[0], q[1] - p[1]) > 0.10:
                # sideways: the robot's depth across the passage, facing the side with more room (the arms reach
                # forward); when both sides are alike, the turn nearer the present heading
                c1, c2 = _wrap(h + math.pi / 2), _wrap(h - math.pi / 2)
                r1, r2 = self._side_room(p, q, dist, 1.0), self._side_room(p, q, dist, -1.0)
                if abs(r1 - r2) > 0.04:
                    h = c1 if r1 > r2 else c2
                else:
                    h = c1 if abs(_wrap(c1 - yaw)) <= abs(_wrap(c2 - yaw)) else c2
            self.headings.append(h)
            yaw = h
        self.status = "moving"
        self.reason = None
        self._bumps = 0
        self.yield_until = None
        self.best_progress = (0.0, 0.0)
        self.t_start = None
        length = sum(math.hypot(q[0] - p[0], q[1] - p[1]) for p, q in zip(way[:-1], way[1:]))
        return {"ok": True, "length_m": round(length, 3), "waypoints": [[round(x, 3), round(y, 3)] for x, y in way]}

    def cancel(self):
        if self.status == "moving":
            self.status = "idle"
        self.path = None
        self.yield_until = None

    def _remaining(self, xy):
        """(index of the segment, the projection's distance along the path, the path's length)."""
        best = None
        acc = 0.0
        total = 0.0
        for k, (p, q) in enumerate(zip(self.path[:-1], self.path[1:])):
            v = np.subtract(q, p)
            L = float(np.linalg.norm(v))
            total += L
        acc = 0.0
        for k, (p, q) in enumerate(zip(self.path[:-1], self.path[1:])):
            v = np.subtract(q, p)
            L = float(np.linalg.norm(v))
            if k < self.seg:
                acc += L
                continue
            t = 0.0 if L < 1e-9 else float(np.clip(np.dot(np.subtract(xy, p), v) / (L * L), 0.0, 1.0))
            dd = float(np.linalg.norm(np.add(p, t * v) - np.asarray(xy)))
            if best is None or dd < best[0] - 1e-6:
                best = (dd, k, acc + t * L)
            acc += L
        return best[1], best[2], total

    def _point_at(self, s):
        acc = 0.0
        for k, (p, q) in enumerate(zip(self.path[:-1], self.path[1:])):
            L = math.hypot(q[0] - p[0], q[1] - p[1])
            if acc + L >= s or k == len(self.path) - 2:
                t = 0.0 if L < 1e-9 else min(1.0, max(0.0, (s - acc) / L))
                return (p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1])), k
            acc += L
        return self.path[-1], len(self.path) - 2

    def tick(self, t, pose, ctrl):
        """One control tick: the controller's base goal set to the look-ahead point (or the final goal)."""
        if self.status != "moving" or self.path is None:
            return
        xy = (float(pose[0]), float(pose[1]))
        k, s, total = self._remaining(xy)
        self.seg = max(self.seg, k)
        if self.t_start is None:
            self.t_start = t
            self.best_progress = (s, t)
        if s > self.best_progress[0] + 0.02:
            self.best_progress = (s, t)
        elif t - self.best_progress[1] > BLOCKED_S and total - s > 0.05:
            self.status = "blocked"
            self.reason = "no_progress"
            ctrl.goal = np.array([pose[0], pose[1], pose[2]], float)
            return
        if total - s <= LOOKAHEAD:
            gx, gy, gyaw = self.goal
            ctrl.goal = np.array([gx, gy, gyaw], float)
            if math.hypot(gx - xy[0], gy - xy[1]) < ARRIVE[0] and abs(_wrap(gyaw - float(pose[2]))) < ARRIVE[1]:
                self.status = "arrived"
            return
        la = LOOKAHEAD if self.narrow is None or not self.narrow[min(k, len(self.narrow) - 1)] else LOOKAHEAD_NARROW
        la = self._lookahead(xy, s, la)
        (cx, cy), kc = self._point_at(s + la)
        ctrl.goal = np.array([cx, cy, self.headings[kc]], float)

    def _path_clearance(self, s0, s1):
        """The smallest clearance of the path between the arc lengths s0 and s1."""
        c = 1e9
        for u in np.arange(s0, s1 + 1e-9, RES):
            (x, y), _ = self._point_at(float(u))
            i, j = self._cell(x, y)
            if 0 <= i < self.nx and 0 <= j < self.ny:
                c = min(c, float(self.dist[i, j]))
        return c

    def _lookahead(self, xy, s, la):
        """The look-ahead distance, shortened (to LOOKAHEAD_NARROW at least) while the straight line from the robot to
        the look-ahead point would pass closer to an obstacle than the path itself does (up to R_SOFT): the robot
        follows the path round a corner instead of cutting it."""
        if self.dist is None:
            return la
        while la > LOOKAHEAD_NARROW + 1e-9:
            p, _ = self._point_at(s + la)
            need = min(self._path_clearance(s, s + la), R_SOFT) - CUT_TOL
            if self._clearance(xy, p, self.dist) >= need:
                return la
            la -= 0.1
        return LOOKAHEAD_NARROW

    def bump(self, t, force, pose, ctrl):
        """The bump stop, once per recorded tick of a walk: `force` = the largest contact force on one of the robot's
        links (not the hands) this tick. Above BUMP_N for BUMP_TICKS ticks the walk ends: the base stops pushing at
        once and yields for BUMP_YIELD_S (its target follows the measured pose, so the contact pushes it free), then
        holds where it is (Cell._tick applies the yield)."""
        if self.status != "moving":
            self._bumps = 0
            return False
        self._bumps = self._bumps + 1 if force > BUMP_N else 0
        if self._bumps < BUMP_TICKS:
            return False
        self.status = "blocked"
        self.reason = "bump"
        self.path = None
        self.yield_until = t + BUMP_YIELD_S
        ctrl.goal = None
        ctrl.vel_cmd = np.zeros(3)
        ctrl.vel = np.zeros(3)
        ctrl.base_target = np.array([float(pose[0]), float(pose[1]), float(pose[2])], float)
        return True

    def yielding(self, t):
        return self.status == "blocked" and self.yield_until is not None and t < self.yield_until

    def state(self, pose=None):
        out = {"status": self.status}
        if self.status == "blocked" and self.reason:
            out["reason"] = self.reason
        if self.goal is not None:
            out["goal"] = [round(v, 4) for v in self.goal]
        if self.path is not None and pose is not None and self.status == "moving":
            k, s, total = self._remaining((float(pose[0]), float(pose[1])))
            out["remaining_m"] = round(total - s, 3)
        return out
