"""Privileged mobile dual-arm curtain controller."""

import json
import os
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation

from fr3_ik import FR3IK, IKError, SIDES, pose_matrix
from mujoco_manipulation import ManipulationError, rot2


ARM_SLICES = (slice(4, 11), slice(12, 19))
UP = np.array([0., 0., 1.])
OPEN = .085
GRIP = 0.
SHAFT_GRASP_INSET = .090
GRASP_OFFSET = .044
APPROACH_OFFSET = .155
LIFT = .185
LOWER_SPEED = .12
ENTRY_GAP = .040
WALL_FACE_X = .66
WALL_CLEARANCE = .018
BASE_STAGING_X = -.035
ALIGN_DURATION = 3.5


class MotionError(RuntimeError):
    pass


def rod_ends(obs):
    return np.asarray(obs["privileged"]["rod"]["endpoints_world_m"])


def grasp_poses(ends, height):
    axis = ends[1] - ends[0]
    axis /= np.linalg.norm(axis)
    across = np.cross(UP, axis)
    across /= np.linalg.norm(across)
    # Grasp the straight shaft inboard of the end collars, clear of their shoulders.
    points = ends + np.outer([SHAFT_GRASP_INSET, -SHAFT_GRASP_INSET], axis)
    return [pose_matrix(point + height * UP, np.column_stack((np.cross(y, -UP), y, -UP)))
            for point, y in zip(points, (-across, across), strict=True)]


def entry_alignment(obs, rod_length):
    """Plan a rod pose on the extension of the eyelet line toward the wall."""
    centers = np.asarray(obs["privileged"]["eyelets"]["centers_world_m"])[:, :2]
    center = centers.mean(axis=0)
    wall_eye = centers[np.argmax(centers[:, 0])]
    axis = np.linalg.svd(centers - center, full_matrices=False)[2][0]
    if axis[0] > 0.:
        axis = -axis
    entry = center + ((wall_eye - center) @ axis) * axis
    room = (WALL_FACE_X - WALL_CLEARANCE - entry[0]) / -axis[0] - rod_length
    gap = min(ENTRY_GAP, room)
    if gap < .025:
        raise MotionError("Insufficient floor space between the wall and the first eyelet")
    return entry - (gap + .5 * rod_length) * axis, float(np.arctan2(axis[1], axis[0]))


def angle_error(target, current):
    return (target - current + np.pi) % (2 * np.pi) - np.pi


class RodCarry:
    """Place the rod on the extension of the eyelet line on the wall side."""

    def __init__(self, urdf, calibration, fixtures, *, initial_rod=None, initial_robot=None):
        self.ik = FR3IK(urdf, calibration)
        self.rod_length = fixtures["rod_length_m"]
        self.initial_rod = initial_rod
        self.initial_robot = initial_robot
        self.reset()

    def reset(self):
        self.phase = "stage" if self.initial_rod is not None else "approach"
        self.stage_goal = None
        self.phase_time = 0.
        self.last_t = None

    def _phase(self, phase, now):
        self.phase, self.phase_time = phase, now

    def _reach_error(self, targets, frame):
        return max(np.linalg.norm(self.ik.tcp_pose(side, frame=frame)[:3, 3] - target[:3, 3])
                   for side, target in zip(SIDES, targets, strict=True))

    def _stage(self, ends, feedback):
        if self.stage_goal is None:
            nominal = self.initial_rod[:, :2]
            current = ends[:, :2]
            a, b = nominal[1] - nominal[0], current[1] - current[0]
            yaw = angle_error(np.arctan2(b[1], b[0]), np.arctan2(a[1], a[0]))
            rotation = rot2(yaw)
            xy = current.mean(axis=0) + rotation @ (self.initial_robot[:2] - nominal.mean(axis=0))
            self.stage_goal = np.r_[xy, self.initial_robot[2] + yaw]
            self.stage_hold = feedback[:20].copy()
        error = self.stage_goal - feedback[:3]
        error[2] = angle_error(self.stage_goal[2], feedback[2])
        if (np.linalg.norm(error[:2]) < .002 and abs(error[2]) < .004
                and np.linalg.norm(feedback[20:23]) < .020):
            return None
        command = self.stage_hold.copy()
        world_to_base = rot2(-feedback[2])
        command[:2] = world_to_base @ np.clip(2.6 * error[:2], -.17, .17)
        command[2] = np.clip(2.4 * error[2], -.23, .23)
        return command.tolist()

    def act(self, t, obs):
        self.ik.observe(obs)
        now = obs["time_s"]
        feedback = np.asarray(obs["robot_state"])
        measured = np.vstack([feedback[joints] for joints in ARM_SLICES])
        ends = rod_ends(obs)
        if self.phase == "stage":
            command = self._stage(ends, feedback)
            if command is not None:
                return command
            self._phase("approach", now)
        first_request = t != self.last_t
        if self.last_t is None:
            self.goals = grasp_poses(ends, APPROACH_OFFSET)
            self.seed = np.array([self.ik.solve(side, goal, restart=True)
                                  for side, goal in zip(SIDES, self.goals, strict=True)])
            self.command = measured.copy()
            self.integral = np.zeros_like(self.command)
            self.base_command = np.zeros(3)
            self.heading = feedback[2]
        if first_request:
            self.prior_command = self.command.copy()
            self.prior_integral = self.integral.copy()
            self.prior_base = self.base_command.copy()
            self.prior_seed = self.seed.copy()
        age = now - self.phase_time

        if first_request and self.phase == "approach" and self._reach_error(self.goals, "world") < .007:
            self._phase("descend", now)
        elif first_request and self.phase == "descend" and age >= 2.5 and self._reach_error(self.goals, "world") < .004:
            self._phase("grip", now)
        elif first_request and self.phase == "grip" and age >= 1.45:
            self.goals = [self.ik.tcp_pose(side, q, frame="carriage")
                          for side, q in zip(SIDES, self.seed, strict=True)]
            self._phase("lift", now)
        elif first_request and self.phase == "lift" and feedback[3] >= .176:
            if ends[:, 2].min() < .14:
                raise MotionError(f"Both rod ends must lift together, got {ends[:, 2].round(4)} m")
            self.rod_goal, self.rod_heading = entry_alignment(obs, self.rod_length)
            # Keep the chassis back far enough for the wall-side elbow to clear.
            self.base_goal = np.array([BASE_STAGING_X, feedback[1] + .85 * (self.rod_goal[1] - ends[:, 1].mean())])
            self._phase("carry", now)
        elif first_request and self.phase == "carry":
            if ends[:, 2].min() < .12:
                raise MotionError(f"Rod slipped during carry, end heights {ends[:, 2].round(4)} m")
            if np.linalg.norm(self.base_goal - feedback[:2]) < .008 and np.linalg.norm(feedback[20:22]) < .018:
                self.align_origin = ends[:, :2].mean(axis=0)
                rod_axis = ends[1, :2] - ends[0, :2]
                self.align_yaw = angle_error(self.rod_heading, np.arctan2(rod_axis[1], rod_axis[0]))
                self.align_tools = [self.ik.tcp_pose(side, q, frame="world")
                                    for side, q in zip(SIDES, self.seed, strict=True)]
                self.trim = np.zeros(3)
                self._phase("align", now)
        elif first_request and self.phase == "align":
            if ends[:, 2].min() < .12:
                raise MotionError(f"Rod slipped during alignment, end heights {ends[:, 2].round(4)} m")
            rod_axis = ends[1, :2] - ends[0, :2]
            error = angle_error(self.rod_heading, np.arctan2(rod_axis[1], rod_axis[0]))
            if (age >= ALIGN_DURATION and np.linalg.norm(self.rod_goal - ends[:, :2].mean(axis=0)) < .004
                    and abs(error) < .010):
                self.goals = [self.ik.tcp_pose(side, q, frame="carriage")
                              for side, q in zip(SIDES, self.seed, strict=True)]
                self._phase("lower", now)
            elif age >= ALIGN_DURATION + .30:
                offset = self.rod_goal - ends[:, :2].mean(axis=0)
                self.trim = np.clip(self.trim + .10 * np.r_[offset, error], -.025, .025)
        elif (first_request and self.phase == "lower" and age >= LIFT / LOWER_SPEED
              and feedback[3] < .004 and ends[:, 2].max() < .031):
            self._phase("release", now)
        elif first_request and self.phase == "release" and age >= .75:
            self._phase("ready", now)

        age = now - self.phase_time
        phase = self.phase
        if age > {"approach": 6., "descend": 4., "grip": 3., "lift": 4., "carry": 15.,
                  "align": 10., "lower": 5., "release": 3., "ready": np.inf}[phase]:
            raise MotionError(f"{phase} timed out at {now:.2f}s, rod ends {ends.round(4).tolist()}")
        if phase == "descend":
            progress = min(age / 2.4, 1.)
            height = APPROACH_OFFSET + (GRASP_OFFSET - APPROACH_OFFSET) * progress
            self.goals = grasp_poses(ends, height)
        if phase == "grip":
            self.goals = grasp_poses(ends, GRASP_OFFSET)
        if phase == "align":
            progress = .5 * (1. - np.cos(np.pi * min(1., age / ALIGN_DURATION)))
            center = self.align_origin + progress * (self.rod_goal - self.align_origin) + self.trim[:2]
            rotation = Rotation.from_euler("z", progress * self.align_yaw + self.trim[2]).as_matrix()
            move = np.r_[center, 0.] - rotation @ np.r_[self.align_origin, 0.]
            self.goals = [pose_matrix(move + rotation @ tool[:3, 3], rotation @ tool[:3, :3])
                          for tool in self.align_tools]
        frame = "world" if phase in ("approach", "descend", "grip", "align") else "carriage"
        desired = np.array([self.ik.solve(side, goal, seed=seed, frame=frame)
                            for side, goal, seed in zip(SIDES, self.goals, self.prior_seed, strict=True)])
        joint_error = desired - measured
        integration = np.where(np.abs(joint_error) < .11, .12 * joint_error, 0.)
        integral = np.clip(self.prior_integral + integration, -.13, .13)
        command = self.prior_command + np.clip(desired + integral - self.prior_command, -.052, .052)
        base = np.zeros(3)
        if phase == "carry":
            yaw = feedback[2]
            world_to_body = Rotation.from_euler("z", -yaw).as_matrix()[:2, :2]
            delta = self.base_goal - feedback[:2]
            world_speed = min(1.8, .13 / max(np.linalg.norm(delta), 1e-6)) * delta
            base[:2] = world_to_body @ world_speed
            base[2] = np.clip(2.6 * angle_error(self.heading, yaw), -.13, .13)
            base = self.prior_base + np.clip(base - self.prior_base, -.012, .012)
        lift = LIFT if phase in ("lift", "carry", "align") else 0.
        opening = GRIP if phase in ("grip", "lift", "carry", "align", "lower") else OPEN
        if phase == "descend":
            opening = OPEN - .038 * min(age / 1.6, 1.)
        if phase == "grip":
            opening = .047 * .5 * (1. + np.cos(np.pi * min(age / 1., 1.)))
        if phase == "lower":
            lift = max(0., LIFT - LOWER_SPEED * age)
        if phase == "release":
            opening = OPEN * min(age / .55, 1.)
        if first_request:
            self.seed, self.command, self.integral, self.base_command = desired, command, integral, base
            self.last_t = t
        return [*base, lift, *command[0], opening, *command[1], opening]



class TrajectoryTracker:
    """Track the fixed-layout reference using the base, carriage and arm encoders."""

    def __init__(self, reference):
        self.reference = reference

    def act(self, t, observation):
        index = min(t, len(self.reference["action"]) - 1)
        command = self.reference["action"][index].copy()
        measured = np.asarray(observation["robot_state"][:20])
        error = self.reference["position"][index] - measured
        error[2] = np.arctan2(np.sin(error[2]), np.cos(error[2]))
        # Allow the encoder trajectory to settle inside the 80 µm / 80 µrad deadband.
        error = np.sign(error) * np.maximum(np.abs(error) - .00008, 0.)
        c, s = np.cos(measured[2]), np.sin(measured[2])
        world_to_base = np.array([[c, s], [-s, c]])
        command[:2] += world_to_base @ np.clip(2.4 * error[:2], -.25, .25)
        command[2] += np.clip(2. * error[2], -.25, .25)
        command[3] += .60 * error[3]
        for joints in (slice(4, 11), slice(12, 19)):
            command[joints] += np.clip(.7 * error[joints], -.14, .14)
        return command


class CurtainOracle:
    def __init__(self, urdf, calibration, fixtures):
        from mujoco_manipulation import Manipulate
        with np.load(Path(__file__).with_name("fixed_layout_motion.npz")) as archive:
            self.fixed = TrajectoryTracker(dict(archive))
        self.fixtures = fixtures
        self.driver_type = Manipulate
        self.carry = RodCarry(urdf, calibration, fixtures, initial_rod=self.fixed.reference["initial_rod"],
                              initial_robot=self.fixed.reference["position"][0])
        with np.load(Path(__file__).with_name("curtain_motion.npz")) as archive:
            self.reference = dict(archive)
        self.reset()

    def reset(self):
        self.carry.reset()
        self.stop_reason = None
        self.held_action = None
        self.floor_frame = None
        self.motion = None
        self.stream = None
        self.step = None

    @property
    def phase(self):
        if self.stop_reason is not None:
            return "holding after a failed manipulation"
        return self.carry.phase if self.motion is None else self.motion.phase

    def act(self, t, obs):
        if self.stop_reason is not None:
            return self.held_action.copy()
        try:
            command = self._advance(t, obs)
        except (ManipulationError, IKError, MotionError) as error:
            self.stop_reason = str(error)
            print(f"Curtain controller stopped at step {t}: {error}", file=sys.stderr, flush=True)
            hold = np.asarray(obs["robot_state"][:20]).copy()
            hold[:3] = 0.
            if self.held_action is not None:
                hold[[11, 19]] = np.asarray(self.held_action)[[11, 19]]
            self.held_action = hold.tolist()
            return self.held_action.copy()
        self.held_action = list(command)
        return command

    def _advance(self, t, obs):
        if self.floor_frame is None:
            from mujoco_manipulation import CurtainFrame
            rings = obs["privileged"]["eyelets"]["centers_world_m"]
            self.floor_frame = CurtainFrame(self.fixed.reference["initial_rings"], rings)
        if self.motion is None:
            action = self.carry.act(t, obs)
            if self.carry.phase != "ready":
                return action
            self.motion = self.driver_type(self.carry.ik, self.reference, action, obs, self.floor_frame)
            self.motion.bore_radius = self.fixtures["eyelet_inner_radius_m"]
            self.motion.seats = np.array([seat["slot_center_world_m"] for seat in self.fixtures["brackets"].values()])
            self.stream = self.motion.sequence()
        if t == self.step:
            return self.motion.repeat(obs).tolist()
        self.motion.update(obs)
        self.motion.servos.clear()
        self.step = t
        action = next(self.stream)
        self.motion.hold_other_hand()
        return action.tolist()


def main():
    given = Path(os.environ.get("ALE_HOME", "/home/user")) / "given"
    fixtures = json.loads((given / "scene_calibration.json").read_text())
    policy = CurtainOracle(given / "mobile_fr3_duo.urdf", given / "calibration.json", fixtures)
    print("READY", flush=True)
    for line in sys.stdin:
        message = json.loads(line)
        kind = message["type"]
        if kind == "close":
            print('{"ok":true}', flush=True)
            return
        if kind == "reset":
            policy.reset()
            reply = {"ok": True}
        elif kind == "act":
            reply = {"action": policy.act(message["t"], message["obs"])}
            if policy.phase == "installed" or policy.stop_reason is not None:
                reply["done"] = True
                if policy.stop_reason is not None:
                    reply["reason"] = policy.stop_reason
        else:
            raise ValueError(f"Unknown request: {kind}")
        print(json.dumps(reply, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
