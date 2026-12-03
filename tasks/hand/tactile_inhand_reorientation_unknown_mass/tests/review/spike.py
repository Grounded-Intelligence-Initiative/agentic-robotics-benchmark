"""Measure palm rest, physical yaw, and sensor cost for the Gate 0 prototype."""

import argparse
import hashlib
import json
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco as mj
import numpy as np


PHYSICS_STEP = 0.002
SUBSTEPS = 10
SETTLE_TICKS = 250
REST_TICKS = 50
WIDTH, HEIGHT = 96, 64
SPAWN = (-0.047, 0.042, 0.155)
OBJECT_FRICTION = "0.75 0.001 0.0001"
PEAK_TIP_LIMIT = 12.0
TIPS = ("if_tip", "mf_tip", "rf_tip", "th_tip")
SHAPES = ("cuboid", "cylinder", "prism", "bracket", "mug", "capsule")


def add_object(root, shape):
    body = ET.SubElement(root.find("worldbody"), "body", name="object", pos=fmt(SPAWN))
    ET.SubElement(body, "freejoint", name="object_pose")
    # Offset ballast in a light shell. This spike uses one specimen per shape.
    ET.SubElement(body, "inertial", pos="0.004 0.001 -0.004", mass="0.048",
                  diaginertia="0.0000065 0.0000102 0.0000124")

    def geom(name, kind, **attributes):
        ET.SubElement(body, "geom", name=f"object_{name}", type=kind, priority="1",
                      friction=OBJECT_FRICTION, solref="0.004 1", condim="6",
                      rgba="0.85 0.49 0.24 1", **attributes)

    if shape == "cuboid":
        geom("solid", "box", size="0.023 0.014 0.011")
    elif shape == "cylinder":
        geom("solid", "cylinder", size="0.019 0.011")
    elif shape == "prism":
        corners = ((-0.021, -0.015), (0.023, -0.010), (-0.004, 0.017))
        vertices = [coord for z in (-0.011, 0.011) for x, y in corners for coord in (x, y, z)]
        ET.SubElement(root.find("asset"), "mesh", name="prism", vertex=fmt(vertices))
        geom("solid", "mesh", mesh="prism")
    elif shape == "bracket":
        geom("stem", "box", size="0.022 0.0075 0.011", pos="0 -0.009 0")
        geom("branch", "box", size="0.008 0.009 0.011", pos="-0.014 0.0075 0")
    elif shape == "mug":
        geom("cup", "cylinder", size="0.016 0.011", pos="-0.005 0 0")
        geom("handle_near", "box", size="0.008 0.003 0.0035", pos="0.016 -0.007 0")
        geom("handle_far", "box", size="0.008 0.003 0.0035", pos="0.016 0.007 0")
        geom("handle_bridge", "box", size="0.003 0.006 0.0035", pos="0.023 0 0")
    else:
        geom("solid", "capsule", size="0.013", fromto="-0.013 0 0 0.013 0 0")


def fmt(values):
    return " ".join(str(value) for value in values)


def angle(q1, q2):
    return 2 * np.arccos(np.clip(abs(np.dot(q1, q2)), 0, 1))


def make_model(source, shape):
    root = ET.parse(source).getroot()
    root.find("compiler").set("meshdir", str(source.parent / "assets"))
    root.find("option").set("timestep", str(PHYSICS_STEP))
    palm = root.find("./worldbody/body[@name='palm']")
    ET.SubElement(palm, "camera", name="wrist", pos="-0.116 -0.040 -0.036",
                  xyaxes="0 1 0  0.23 0 -1", fovy="57")
    ET.SubElement(root.find("worldbody"), "geom", name="catch_floor", type="plane",
                  size="0.25 0.25 0.01", rgba="0.24 0.25 0.29 1")
    visual = ET.SubElement(root, "visual")
    ET.SubElement(visual, "global", offwidth=str(WIDTH), offheight=str(HEIGHT))
    ET.SubElement(visual, "quality", shadowsize="256", offsamples="0")
    add_object(root, shape)
    return mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


class Hand:
    def __init__(self, source, shape, seed=37):
        self.model = make_model(source, shape)
        self.data = mj.MjData(self.model)
        self.rng = np.random.default_rng(seed)
        self.bias = self.rng.uniform(-0.035, 0.035, (4, 1, 1))
        self.dead = self.rng.integers(16, size=4)
        self.tip_ids = {self.model.geom(name).id: i for i, name in enumerate(TIPS)}
        self.object_body = self.model.body("object").id
        self.object_geoms = set(np.flatnonzero(self.model.geom_bodyid == self.object_body))
        self.joints = self.model.actuator_trnid[:, 0]
        self.qpos = self.model.jnt_qposadr[self.joints]
        self.qvel = self.model.jnt_dofadr[self.joints]
        self.object_pos = self.data.joint("object_pose").qpos[:3]
        self.object_quat = self.data.joint("object_pose").qpos[3:]
        self.ctrl = self.data.ctrl
        self.renderer = None
        self.render_options = mj.MjvOption()
        # At wrist-camera resolution use the hand's collision surfaces as a
        # low-detail raster mesh. The object, including the handle, still uses
        # its original geometry.
        self.render_options.geomgroup[1] = False
        self.force = np.zeros(6)
        self.pose = self.data.joint("object_pose").qpos
        mj.mj_forward(self.model, self.data)

    def step(self, command):
        self.ctrl[:] = np.clip(command, *self.model.actuator_ctrlrange.T)
        mj.mj_step(self.model, self.data, nstep=SUBSTEPS)

    def contacts(self):
        for idx in range(self.data.ncon):
            contact = self.data.contact[idx]
            if contact.geom1 in self.object_geoms:
                other = contact.geom2
            elif contact.geom2 in self.object_geoms:
                other = contact.geom1
            else:
                continue
            yield idx, other, contact

    def supported(self):
        hand_contact = False
        floor = self.model.geom("catch_floor").id
        for _, other, _ in self.contacts():
            if other == floor:
                return False
            hand_contact = True
        return hand_contact

    def in_workspace(self):
        x, y, z = self.object_pos
        return bool(-0.101 < x < -0.011 and -0.016 < y < 0.094 and 0.116 < z < 0.235)

    def pad_loads(self):
        normal = np.zeros(4)
        for idx, other, _ in self.contacts():
            if other in self.tip_ids:
                mj.mj_contactForce(self.model, self.data, idx, self.force)
                normal[self.tip_ids[other]] += self.force[0]
        return normal

    def tactile(self):
        taxels = np.zeros((4, 4, 4))
        shear = np.zeros((4, 2))
        normal = np.zeros(4)
        for idx, other, contact in self.contacts():
            if other not in self.tip_ids:
                continue
            pad = self.tip_ids[other]
            tip = self.data.geom(other)
            xyz = tip.xmat.reshape(3, 3).T @ (contact.pos - tip.xpos)
            uv = np.clip(1.5 + xyz[:2] / 0.006, 0, 3)
            grid = np.arange(4)
            weights = np.maximum(1 - abs(grid - uv[0]), 0)[:, None] * np.maximum(
                1 - abs(grid - uv[1]), 0
            )[None, :]
            mj.mj_contactForce(self.model, self.data, idx, self.force)
            taxels[pad] += self.force[0] * weights
            normal[pad] += self.force[0]
            tangent = contact.frame.reshape(3, 3)[1:].T @ self.force[1:3]
            sign = 1 if other == contact.geom2 else -1
            shear[pad] += sign * (tip.xmat.reshape(3, 3).T @ tangent)[:2]
        taxels = np.clip(taxels + self.bias + self.rng.normal(0, 0.012, taxels.shape), 0, 8)
        taxels.reshape(4, 16)[np.arange(4), self.dead] = 0
        shear += self.rng.normal(0, 0.012, shear.shape)
        return np.concatenate((taxels.ravel(), shear.ravel())), normal

    def frame(self):
        if self.renderer is None:
            self.renderer = mj.Renderer(self.model, height=HEIGHT, width=WIDTH)
        self.renderer.update_scene(self.data, camera="wrist", scene_option=self.render_options)
        self.renderer.scene.flags[mj.mjtRndFlag.mjRND_SHADOW] = False
        return self.renderer.render()


def run(shape, source, seed, duration, commands, capture, camera_every=1):
    start = time.perf_counter()
    hand = Hand(source, shape, seed)
    if hand.model.nu != 16:
        raise ValueError(f"Expected 16 hand actuators, found {hand.model.nu}")
    neutral = np.zeros(16)
    for _ in range(SETTLE_TICKS):
        hand.step(neutral)
    settled = hand.pose.copy()
    rotation = np.array([2**-0.5, 0, 0, 2**-0.5])
    goal = np.empty(4)
    mj.mju_mulQuat(goal, rotation, settled[3:])
    sensor_hash, frame_hash = hashlib.sha256(), hashlib.sha256()
    max_rest_position, max_rest_angle, max_force, contact_ticks = 0.0, 0.0, 0.0, 0
    peak_four_tick_force = 0.0
    recent_forces = np.zeros((4, 4))
    all_in_workspace = True
    final_errors = []
    poses = []
    for tick in range(round(50 * duration)):
        offset = tick - REST_TICKS
        command = commands[min(offset, len(commands) - 1)] if offset >= 0 and len(commands) else neutral
        hand.step(command)
        all_in_workspace &= hand.in_workspace()
        tactile, normal = hand.tactile()
        contact_ticks += bool(np.any(normal))
        max_force = max(max_force, float(np.max(normal)))
        recent_forces[tick % 4] = normal
        peak_four_tick_force = max(peak_four_tick_force, float(np.min(recent_forces, axis=0).max()))
        sample = np.concatenate((hand.data.qpos[hand.qpos], hand.data.qvel[hand.qvel], hand.ctrl, tactile))
        sensor_hash.update(sample.astype("<f8", copy=False).tobytes())
        if capture and tick % camera_every == 0:
            frame_hash.update(hand.frame().tobytes())
        if tick < REST_TICKS:
            max_rest_position = max(max_rest_position, float(np.linalg.norm(hand.object_pos - settled[:3])))
            max_rest_angle = max(max_rest_angle, float(angle(hand.object_quat, settled[3:])))
        if tick >= round(50 * duration) - REST_TICKS:
            final_errors.append(float(angle(hand.object_quat, goal)))
        poses.append(hand.pose.copy())
    if hand.renderer is not None:
        hand.renderer.close()
    return {
        "shape": shape, "seed": seed, "simulated_seconds": duration,
        "wall_seconds": time.perf_counter() - start,
        "sensor_sha256": sensor_hash.hexdigest(), "frame_sha256": frame_hash.hexdigest() if capture else None,
        "settled_pose": settled.tolist(), "final_pose": hand.pose.tolist(),
        "rest_drift_mm": 1000 * max_rest_position, "rest_drift_rad": max_rest_angle,
        "yaw_hold_mean_error_rad": float(np.mean(final_errors)),
        "yaw_hold_max_error_rad": max(final_errors), "on_hand_at_end": hand.supported(),
        "in_workspace_throughout": all_in_workspace,
        "minimum_height_m": float(np.min(np.asarray(poses)[:, 2])),
        "peak_tip_force_n": max_force, "peak_four_tick_tip_force_n": peak_four_tick_force,
        "tip_contact_ticks": contact_ticks,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("menagerie_hand", type=lambda path: Path(path).resolve())
    parser.add_argument("--shape", choices=SHAPES, default="cuboid")
    parser.add_argument("--seed", type=int, default=37)
    parser.add_argument("--seconds", type=float, default=80)
    parser.add_argument("--commands", type=Path)
    parser.add_argument("--no-camera", action="store_true")
    parser.add_argument("--camera-every", type=int, default=1,
                        help="Render every Nth tick instead of every tick")
    args = parser.parse_args()
    commands = json.loads(args.commands.read_text()) if args.commands else []
    print(json.dumps(run(args.shape, args.menagerie_hand, args.seed, args.seconds, commands,
                         not args.no_camera, max(1, args.camera_every))))


if __name__ == "__main__":
    main()
