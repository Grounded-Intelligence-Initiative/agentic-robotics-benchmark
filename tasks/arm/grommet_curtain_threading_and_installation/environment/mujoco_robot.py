"""Import and control the task's physical Mobile FR3 Duo in MuJoCo."""

import json
from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from curtain_scoring import GRIPPER_CLEARANCE

DESCRIPTION = Path(__file__).with_name("robot_description")
SIDES = ("left", "right")
HOME = np.array([0., -.55, 0., -1.90, 0., 2., .70])
BASE_JOINT = "duo_base_free"
LIFT_JOINT = "franka_spine_vertical_joint"
STEER = ("tmrv0_2_joint_0", "tmrv0_2_joint_2")
DRIVE = ("tmrv0_2_joint_1", "tmrv0_2_joint_3")
LIFT_LIMIT = .827
LIFT_SPEED = .28
OPEN_WIDTH = .085
CLOSED_ANGLE = .8
WHEEL_RADIUS = .05
WHEEL_SPEED = 14.


def arm_joints(side):
    return [f"{side}_fr3v2_1_joint{i}" for i in range(1, 8)]


def finger_joint(side):
    return f"{side}_robotiq_85_left_knuckle_joint"


def short_name(name):
    return name.rsplit("/", 1)[-1]


def add_sensors(spec):
    bodies = {short_name(body.name): body for body in spec.bodies}
    calibration = json.loads((DESCRIPTION / "calibration.json").read_text())
    for name, stream in calibration["streams"].items():
        transform = np.array(stream["T_parent_camera"])
        size = np.array([stream["width"], stream["height"]])
        intrinsics = stream["intrinsics"]
        # The calibration uses optical right/down/forward. MuJoCo uses right/up/backward.
        rotation = transform[:3, :3] @ np.diag([1., -1., -1.])
        principal = (np.array([intrinsics["cx"], intrinsics["cy"]]) - size / 2) * [1., -1.]
        bodies[stream["parent_link"]].add_camera(
            name=name, pos=transform[:3, 3], quat=Rotation.from_matrix(rotation).as_quat(scalar_first=True),
            resolution=size, sensor_size=size / 1000, focal_pixel=[intrinsics["fx"], intrinsics["fy"]],
            principal_pixel=principal,
        )

    urdf = ET.parse(DESCRIPTION / "mobile_fr3_duo.urdf")
    for side in SIDES:
        tcp = f"{side}_tcp"
        joint = next(j for j in urdf.findall("joint") if j.find("child").get("link") == tcp)
        origin = joint.find("origin")
        quat = Rotation.from_euler("xyz", np.fromstring(origin.get("rpy"), sep=" ")).as_quat(scalar_first=True)
        bodies[joint.find("parent").get("link")].add_site(
            name=tcp, pos=np.fromstring(origin.get("xyz"), sep=" "), quat=quat,
            size=[.004, .004, .004], rgba=[.1, .85, 1., .75], group=4,
        )


def position_servo(spec, joint, name, kp, kv, force, *, bounded=True):
    servo = spec.add_actuator(name=name, target=joint.name, trntype=mujoco.mjtTrn.mjTRN_JOINT,
                              forcelimited=True, forcerange=[-force, force])
    servo.set_to_position(kp=kp, kv=kv, inheritrange=bounded)
    return servo


def deduplicate_materials(spec):
    # The USD instances author identical materials at separate prim paths.
    by_appearance = {}
    duplicates = {}
    for material in spec.materials:
        if not material.name.startswith("duo/"):
            continue
        key = (tuple(material.rgba), material.emission, material.specular, material.shininess,
               material.reflectance, material.metallic, material.roughness, material.texuniform,
               tuple(material.texrepeat), tuple(material.textures))
        first = by_appearance.setdefault(key, material.name)
        if first != material.name:
            duplicates[material.name] = first
    for geom in spec.geoms:
        if geom.material in duplicates:
            geom.material = duplicates[geom.material]
    for material in list(spec.materials):
        if material.name in duplicates:
            spec.delete(material)


def bevel_fingertips(spec):
    """Mirror the diagonal pad cut across both jaws of each gripper."""
    bodies = {short_name(body.name): body for body in spec.bodies}
    for arm in SIDES:
        for side, inward in zip(SIDES, (-1, 1), strict=True):
            fingertip = bodies[f"{arm}_robotiq_85_{side}_finger_tip_link"]
            for geom in fingertip.geoms:
                mesh = spec.mesh(geom.meshname)
                vertices = np.asarray(mesh.uservert).reshape(-1, 3).copy()
                # The flat distal pad starts at Z = 31 mm. Move its outer surface toward
                # the inner face along this span, leaving a thin edge at the old end.
                inner = inward * (inward * vertices[:, 0]).max()
                end = vertices[:, 2].max()
                fraction = np.clip((vertices[:, 2] - .031) / (end - .031), 0., 1.)
                vertices[:, 0] += .994 * fraction * (inner - vertices[:, 0])
                mesh.uservert = vertices.ravel()
                if geom.contype:
                    # The benchmark uses a high-grip approximation on the shaft for loaded wrist turns at 240 Hz.
                    spec.add_pair(geomname1=geom.name, geomname2="rod_shaft", condim=3,
                                  friction=[100., 100., .005, .0001, .0001],
                                  solref=[.0085, 1.], solreffriction=[0., -2000.],
                                  solimp=[.98, .995, .001, .5, 2.])
                    spec.add_pair(geomname1=geom.name, geomname2="floor", condim=3,
                                  friction=[1., 1., .005, .0001, .0001],
                                  solref=[-47000., -390.], solimp=[.935, .9725, .0015, .5, 2.])
                    geom.priority = 1
                    geom.solref = [.0085, 1.]
                    geom.solimp = [.97, .995, .001, .5, 2.]


def build_robot_scene(scene_path):
    root = ET.parse(scene_path).getroot()
    root.find("compiler").set("conflict", "merge")
    asset = DESCRIPTION / "mobile_fr3_duo_mujoco.usda"
    ET.SubElement(root.find("asset"), "model", name="duo", file=str(asset), content_type="text/usd")
    ET.SubElement(root.find("worldbody"), "attach", model="duo", prefix="duo")
    spec = mujoco.MjSpec.from_string(ET.tostring(root, encoding="unicode"))
    # Reduce creep in loaded grasps under the elliptic contact solver.
    spec.option.impratio = 10.
    deduplicate_materials(spec)

    # The source has explicit inertials. Thin visual parts still need shell mesh compilation.
    visuals = {geom.meshname for geom in spec.geoms if not (geom.contype or geom.conaffinity)}
    for mesh in spec.meshes:
        if mesh.name in visuals:
            mesh.inertia = mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL
    for geom in spec.geoms:
        if geom.name.startswith("duo/") and (geom.contype or geom.conaffinity):
            # Preserve the USD articulation's disabled self-collisions and keep scene contacts.
            geom.contype = 16
            geom.conaffinity = 15
            geom.group = 3
    base = next(body for body in spec.bodies if body.name.startswith("duo/") and short_name(body.name) == "base_link")
    base.joints[0].name = BASE_JOINT
    base.pos = [-.57, 0., .009]
    base.quat = [2 ** -.5, 0., 0., -(2 ** -.5)]
    base.joints[0].align = 0

    for actuator in list(spec.actuators):
        spec.delete(actuator)
    joints = {short_name(joint.name): joint for joint in spec.joints}
    for side in SIDES:
        for i, name in enumerate(arm_joints(side)):
            kp, kv, force = (840., 64., 87.) if i < 4 else (320., 23., 12.)
            position_servo(spec, joints[name], name, kp, kv, force)
        position_servo(spec, joints[finger_joint(side)], f"{side}_gripper", 64., 2., 8.)

    # These imported joint equalities transmit the knuckle drive through the four-bar
    # linkage. Soft mimic joints let the motor reach its target while the pads splay.
    for coupling in spec.equalities:
        if coupling.type == mujoco.mjtEq.mjEQ_JOINT and "_robotiq_85_" in coupling.name1:
            coupling.solref = [.0085, 1.]
            coupling.solimp = [.995, .999, .0001, .5, 2.]

    lift = joints[LIFT_JOINT]
    lift.range = [0., LIFT_LIMIT]
    position_servo(spec, lift, "lift", 90000., 3700., 900.)
    for name in STEER:
        servo = position_servo(spec, joints[name], name, 110., 14., 110., bounded=False)
        servo.ctrlrange = [-2 * np.pi, 2 * np.pi]
        servo.ctrllimited = False
    for name in DRIVE:
        servo = spec.add_actuator(name=name, target=joints[name].name, trntype=mujoco.mjtTrn.mjTRN_JOINT,
                                 ctrllimited=True, ctrlrange=[-WHEEL_SPEED, WHEEL_SPEED],
                                 forcelimited=True, forcerange=[-75., 75.])
        servo.set_to_velocity(kv=8.)

    bevel_fingertips(spec)
    add_sensors(spec)
    return spec.compile()


class MobileFR3Duo:
    """Commands joint positions, jaw openings, lift height and a body-frame base twist."""

    def __init__(self, model, data):
        self.model = model
        self.data = data
        joints = {short_name(model.joint(i).name): i for i in range(model.njnt)}
        self._arm_joints = {side: [joints[name] for name in arm_joints(side)] for side in SIDES}
        self._arm_drive = {side: [model.actuator(name).id for name in arm_joints(side)] for side in SIDES}
        self._jaw = {side: joints[finger_joint(side)] for side in SIDES}
        self._jaw_drive = {side: model.actuator(f"{side}_gripper").id for side in SIDES}
        self._lift = joints[LIFT_JOINT]
        self._lift_drive = model.actuator("lift").id
        self._steer = [joints[name] for name in STEER]
        self._steer_drive = [model.actuator(name).id for name in STEER]
        self._drive = [model.actuator(name).id for name in DRIVE]
        self._base = model.jnt_bodyid[joints[BASE_JOINT]]
        bodies = {short_name(model.body(i).name): i for i in range(model.nbody)}
        self._fingers = [bodies[f"{arm}_robotiq_85_{finger}_finger_tip_link"] for arm in SIDES for finger in SIDES]
        self._twist = np.zeros(3)

    def reset(self):
        for side in SIDES:
            self.data.qpos[self.model.jnt_qposadr[self._arm_joints[side]]] = HOME
            self.set_arm(side, HOME)
            self.set_gripper(side, OPEN_WIDTH)
        self.set_lift(0.)
        self._twist[:] = 0.
        mujoco.mj_kinematics(self.model, self.data)
        rotation = self.data.xmat[self._base].reshape(3, 3)
        relative = self.data.xanchor[self._steer] - self.data.xpos[self._base]
        self._wheel_xy = (relative @ rotation)[:, :2]

    def arm_limits(self, side):
        return self.model.jnt_range[self._arm_joints[side]]

    def base_velocity_limits(self):
        """Return the single-axis speed limits for forward, left and yaw."""
        speed = WHEEL_RADIUS * WHEEL_SPEED
        return speed, speed, speed / np.linalg.norm(self._wheel_xy, axis=1).max()

    def action_limits(self):
        """Limits for base twist, lift, left arm/jaw and right arm/jaw."""
        speeds = np.asarray(self.base_velocity_limits())
        return np.vstack((np.column_stack((-speeds, speeds)), [0., LIFT_LIMIT],
                          self.arm_limits("left"), [0., OPEN_WIDTH],
                          self.arm_limits("right"), [0., OPEN_WIDTH]))

    def set_arm(self, side, radians):
        angles = np.asarray(radians, dtype=float)
        if angles.shape != (7,) or not np.isfinite(angles).all():
            raise ValueError("Expected seven finite joint angles")
        bounds = self.arm_limits(side)
        self.data.ctrl[self._arm_drive[side]] = np.clip(angles, bounds[:, 0], bounds[:, 1])

    def set_gripper(self, side, opening_m):
        if not np.isfinite(opening_m):
            raise ValueError("Expected a finite gripper opening")
        self.data.ctrl[self._jaw_drive[side]] = CLOSED_ANGLE * (1 - np.clip(opening_m, 0., OPEN_WIDTH) / OPEN_WIDTH)

    def set_lift(self, height_m):
        if not np.isfinite(height_m):
            raise ValueError("Expected a finite lift height")
        self._lift_target = np.clip(height_m, 0., LIFT_LIMIT)

    def set_base_velocity(self, forward_mps, left_mps, yaw_rad_s=0.):
        twist = np.array([forward_mps, left_mps, yaw_rad_s], dtype=float)
        if not np.isfinite(twist).all():
            raise ValueError("Expected a finite body-frame velocity")
        self._twist[:] = twist

    def update_controls(self):
        rise = LIFT_SPEED * self.model.opt.timestep
        delta = self._lift_target - self.data.ctrl[self._lift_drive]
        self.data.ctrl[self._lift_drive] += np.clip(delta, -rise, rise)

        x, y = self._wheel_xy.T
        rolling = self._twist[:2] + self._twist[2] * np.column_stack((-y, x))
        speeds = np.linalg.norm(rolling, axis=1)
        # Limit both drive wheels by the same factor to preserve the requested direction.
        speeds /= max(1., speeds.max() / (WHEEL_RADIUS * WHEEL_SPEED))
        radians = self.data.qpos[self.model.jnt_qposadr[self._steer]]
        for i, current in enumerate(radians):
            if speeds[i] < 1e-6:
                self.data.ctrl[self._drive[i]] = 0.
                continue
            desired = np.arctan2(rolling[i, 1], rolling[i, 0])
            error = (desired - current + np.pi) % (2 * np.pi) - np.pi
            direction = 1.
            if abs(error) > np.pi / 2:
                error -= np.copysign(np.pi, error)
                direction = -1.
            self.data.ctrl[self._steer_drive[i]] = current + error
            self.data.ctrl[self._drive[i]] = direction * speeds[i] * np.cos(error) / WHEEL_RADIUS

    def state(self):
        """Read measured state, with base velocity in body-frame m/s, m/s and rad/s."""
        m, d = self.model, self.data
        measured = {side: d.qpos[m.jnt_qposadr[self._arm_joints[side]]].tolist() for side in SIDES}
        width = {side: float(np.clip(OPEN_WIDTH * (1 - d.qpos[m.jnt_qposadr[self._jaw[side]]] / CLOSED_ANGLE),
                                     0., OPEN_WIDTH)) for side in SIDES}
        xmat = d.xmat[self._base].reshape(3, 3)
        spatial_velocity = np.empty(6)
        mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_XBODY, self._base, spatial_velocity, 1)
        return dict(arm_q_rad=measured, gripper_opening_m=width,
                    lift_height_m=float(d.qpos[m.jnt_qposadr[self._lift]]),
                    base_position_m=d.xpos[self._base].tolist(), base_yaw_rad=float(np.arctan2(xmat[1, 0], xmat[0, 0])),
                    base_velocity=[float(spatial_velocity[i]) for i in (3, 4, 2)],
                    tcp_positions_m={side: d.site(f"{side}_tcp").xpos.tolist() for side in SIDES})

    def feedback(self, data):
        """Read positions then velocities, in the same order for both 20-value halves."""
        m = self.model
        rotation = data.xmat[self._base].reshape(3, 3)
        heading = np.arctan2(rotation[1, 0], rotation[0, 0])
        spatial_velocity = np.empty(6)
        mujoco.mj_objectVelocity(m, data, mujoco.mjtObj.mjOBJ_XBODY, self._base, spatial_velocity, 1)
        position = [*data.xpos[self._base, :2], heading, data.qpos[m.jnt_qposadr[self._lift]]]
        velocity = [*spatial_velocity[3:5], spatial_velocity[2], data.qvel[m.jnt_dofadr[self._lift]]]
        for side in SIDES:
            arm = self._arm_joints[side]
            jaw = self._jaw[side]
            raw_width = OPEN_WIDTH * (1 - data.qpos[m.jnt_qposadr[jaw]] / CLOSED_ANGLE)
            width_rate = (-OPEN_WIDTH / CLOSED_ANGLE * data.qvel[m.jnt_dofadr[jaw]]
                          if 0. < raw_width < OPEN_WIDTH else 0.)
            position.extend((*data.qpos[m.jnt_qposadr[arm]], np.clip(raw_width, 0., OPEN_WIDTH)))
            velocity.extend((*data.qvel[m.jnt_dofadr[arm]], width_rate))
        return np.array((*position, *velocity))

    def grippers_clear(self, rod, half_length, eyelets):
        d = self.data
        fingers = d.xpos[self._fingers]
        axis = d.xmat[rod].reshape(3, 3)[:, 1]
        relative = fingers - d.xpos[rod]
        along = np.clip(relative @ axis, -half_length, half_length)
        to_rod = relative - along[:, None] * axis
        if np.any(np.linalg.norm(to_rod, axis=1) < GRIPPER_CLEARANCE):
            return False
        curtain = np.vstack((d.xpos[eyelets], d.flexvert_xpos))
        return bool(np.all(np.linalg.norm(fingers[:, None] - curtain, axis=2) >= GRIPPER_CLEARANCE))
