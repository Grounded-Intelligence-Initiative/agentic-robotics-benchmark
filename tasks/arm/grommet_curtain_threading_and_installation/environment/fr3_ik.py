"""Public joint-limited pose IK for the calibrated Mobile FR3 Duo gripper TCPs."""

import json
from pathlib import Path

import mujoco
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


SIDES = ("left", "right")
POSITION_WEIGHT = 10.
POSTURE_WEIGHT = .003


class IKError(RuntimeError):
    """The requested pose could not be reached within the requested tolerances."""


def pose_matrix(position, rotation):
    pose = np.eye(4)
    pose[:3, :3] = rotation
    pose[:3, 3] = position
    return pose


def inverse_pose(pose):
    rotation = pose[:3, :3].T
    return pose_matrix(-rotation @ pose[:3, 3], rotation)


def rotation_log_jacobian(rotvec):
    """Map a small spatial rotation to the change in its rotation vector."""
    x, y, z = rotvec
    skew = np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])
    angle = np.linalg.norm(rotvec)
    half_angle = .5 * angle
    factor = ((1. - half_angle / np.tan(half_angle)) / angle ** 2
              if angle > .001 else 1. / 12. + angle ** 2 / 720.)
    return np.eye(3) - .5 * skew + factor * (skew @ skew)


class FR3IK:
    """Solve TCP targets in the base, carriage, or world frame using public feedback."""

    def __init__(self, urdf, calibration):
        spec = mujoco.MjSpec.from_file(str(urdf))
        # The public URDF has kinematics only. These inertials let MuJoCo compile it.
        for body in spec.bodies:
            if body.joints:
                body.mass = 1.
                body.inertia = [.01, .01, .01]
        for side in SIDES:
            name = f"{side}_tcp"
            spec.body(name).add_site(name=name, size=[.001] * 3)
        head = json.loads(Path(calibration).read_text())["streams"]["head_zed_left_rgb"]
        optical = np.asarray(head["T_parent_camera"])
        spec.body(head["parent_link"]).add_site(
            name="head_optical", size=[.001] * 3, pos=optical[:3, 3],
            quat=Rotation.from_matrix(optical[:3, :3]).as_quat(scalar_first=True),
        )

        self.model = spec.compile()
        self.data = mujoco.MjData(self.model)
        self._sites = {side: self.model.site(f"{side}_tcp").id for side in SIDES}
        self._head = self.model.site("head_optical").id
        self._carriage = self.model.body("franka_spine_mounting_point").id
        self._lift = self.model.joint("franka_spine_vertical_joint").qposadr.item()
        self._qpos, self._dofs, self._bounds = {}, {}, {}
        for side in SIDES:
            ids = [self.model.joint(f"{side}_fr3v2_1_joint{i}").id for i in range(1, 8)]
            self._qpos[side] = self.model.jnt_qposadr[ids]
            self._dofs[side] = self.model.jnt_dofadr[ids]
            self._bounds[side] = self.model.jnt_range[ids].T
        self._jacp = np.empty((3, self.model.nv))
        self._jacr = np.empty_like(self._jacp)
        self._measured = None
        self._world_from_base = None

    def observe(self, obs):
        """Use the measured lift and arm positions. World IK also uses the head pose."""
        state = np.asarray(obs["robot_state"], dtype=float)
        if state.shape != (40,) or not np.isfinite(state).all():
            raise ValueError("Expected 40 finite robot values")
        head = obs.get("cameras", {}).get("head", {}).get("T_world_camera")
        if head is not None:
            head = np.asarray(head, dtype=float)
            if head.shape != (4, 4) or not np.isfinite(head).all():
                raise ValueError("Expected a finite 4x4 head optical transform")
        self.data.qpos[self._lift] = state[3]
        self._measured = {"left": state[4:11].copy(), "right": state[12:19].copy()}
        mujoco.mj_kinematics(self.model, self.data)
        # The head camera moves with the lift carriage, so its calibrated pose
        # resolves chassis height and tilt in addition to the planar feedback.
        self._world_from_base = None if head is None else head @ inverse_pose(self._site_pose(self._head))

    def _frame_from_base(self, frame):
        if self._measured is None:
            raise RuntimeError("Call observe() before requesting kinematics")
        if frame == "base":
            return np.eye(4)
        if frame == "carriage":
            body = self.data.body(self._carriage)
            return inverse_pose(pose_matrix(body.xpos, body.xmat.reshape(3, 3)))
        if frame == "world":
            if self._world_from_base is None:
                raise ValueError("World-frame targets require the head optical transform in observe()")
            return self._world_from_base
        raise ValueError("Expected frame='base', 'carriage', or 'world'")

    def _site_pose(self, site):
        return pose_matrix(self.data.site_xpos[site], self.data.site_xmat[site].reshape(3, 3))

    def _tcp_in_base(self, side, q):
        self.data.qpos[self._qpos[side]] = q
        mujoco.mj_kinematics(self.model, self.data)
        return self._site_pose(self._sites[side])

    def tcp_pose(self, side, q=None, *, frame="world"):
        """Return the calibrated TCP pose in the selected frame."""
        frame_from_base = self._frame_from_base(frame)
        return frame_from_base @ self._tcp_in_base(side, self._measured[side] if q is None else q)

    def solve(self, side, goal, *, frame="world", seed=None, restart=False,
              position_tol=.0005, rotation_tol_rad=.01):
        """Return seven joint angles for a TCP pose in the selected frame or raise IKError."""
        frame_from_base = self._frame_from_base(frame)
        goal = np.asarray(goal, dtype=float)
        if goal.shape != (4, 4) or not np.isfinite(goal).all():
            raise ValueError("Expected a finite 4x4 TCP goal")
        rotation = goal[:3, :3]
        if (not np.allclose(rotation @ rotation.T, np.eye(3), atol=1e-6)
                or np.linalg.det(rotation) <= 0. or not np.allclose(goal[3], [0., 0., 0., 1.])):
            raise ValueError("Expected a rigid TCP transform")
        reference = self._measured[side] if seed is None else np.asarray(seed, dtype=float)
        if reference.shape != (7,) or not np.isfinite(reference).all():
            raise ValueError("Expected seven finite seed joint angles")
        lo, hi = self._bounds[side]
        reference = np.clip(reference, lo + 1e-7, hi - 1e-7)
        target = inverse_pose(frame_from_base) @ goal
        axes = self._dofs[side]

        def residual(q):
            pose = self._tcp_in_base(side, q)
            delta = Rotation.from_matrix(pose[:3, :3] @ target[:3, :3].T).as_rotvec()
            return np.r_[POSITION_WEIGHT * (pose[:3, 3] - target[:3, 3]),
                         delta, POSTURE_WEIGHT * (q - reference)]

        def jacobian(q):
            delta = residual(q)[3:6]
            mujoco.mj_comPos(self.model, self.data)
            mujoco.mj_jacSite(self.model, self.data, self._jacp, self._jacr, self._sites[side])
            return np.vstack((POSITION_WEIGHT * self._jacp[:, axes],
                              rotation_log_jacobian(delta) @ self._jacr[:, axes],
                              POSTURE_WEIGHT * np.eye(7)))

        starts = [reference]
        if restart:
            rng = np.random.default_rng(18)
            starts += [(lo + hi) / 2, *(reference + rng.normal(0, .75, (6, 7)))]
        best = None
        for start in starts:
            result = least_squares(residual, np.clip(start, lo + 1e-7, hi - 1e-7), jac=jacobian,
                                   bounds=(lo, hi), max_nfev=80, ftol=1e-9, xtol=1e-9, gtol=1e-9)
            error = result.fun
            position_error = np.linalg.norm(error[:3]) / POSITION_WEIGHT
            rotation_error = np.linalg.norm(error[3:6])
            if position_error <= position_tol and rotation_error <= rotation_tol_rad:
                return result.x
            quality = np.linalg.norm(error[:6])
            if best is None or quality < best[0]:
                best = quality, position_error, rotation_error
        _, position_error, rotation_error = best
        raise IKError(f"{side} TCP goal {goal[:3, 3].round(4)} in {frame} unreachable at requested precision "
                      f"({position_error * 1000:.2f} mm, {np.degrees(rotation_error):.2f} deg)")
