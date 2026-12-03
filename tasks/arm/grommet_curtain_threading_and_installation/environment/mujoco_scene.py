"""MuJoCo scene for the six-eyelet curtain task."""

import argparse
from base64 import b64encode
from contextlib import ExitStack, contextmanager
from io import BytesIO
import json
import os
from pathlib import Path

if not os.environ.get("DISPLAY") and not os.environ.get("WAYLAND_DISPLAY"):
    os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np

from curtain_scoring import score_curtain


MODEL_PATH = Path(__file__).with_suffix(".xml")
EYELETS = tuple(f"ring_{i}" for i in range(6))
RGBD_STREAMS = {
    "head": ("head_zed_left_rgb", "head_zed_depth"),
    "left_wrist": ("left_wrist_d405_rgb", "left_wrist_d405_depth"),
    "right_wrist": ("right_wrist_d405_rgb", "right_wrist_d405_depth"),
    "global": ("agent_global", None),
}
GLOBAL_DEPTH_RANGE_M = (.15, 10.)
CONTROL_DT = .05
ROD_HALF_LENGTH = .3905
EYELET_INNER_RADIUS = .02032
ARM_SLICES = (slice(4, 11), slice(12, 19))


def encode_observation(frame):
    """Encode the sampled arrays for the submission's JSON-lines interface."""
    from PIL import Image

    def as_png(array):
        with BytesIO() as stream:
            Image.fromarray(array).save(stream, format="PNG", compress_level=1)
            return b64encode(stream.getvalue()).decode("ascii")

    cameras = {}
    for name, view in frame["cameras"].items():
        cameras[name] = dict(rgb=as_png(view["rgb"]), depth_mm=as_png(view["depth_mm"]),
                             K=view["K"].tolist(), T_world_camera=view["T_world_camera"].tolist(),
                             depth_range_m=view["depth_range_m"])
    return {**frame, "cameras": cameras, "robot_state": frame["robot_state"].tolist()}


class CurtainScene:
    """Load the MJCF and reset to its fixed layout."""

    def __init__(self, *, robot=False):
        self.robot = None
        if robot:
            from mujoco_robot import MobileFR3Duo, build_robot_scene

            self.model = build_robot_scene(MODEL_PATH)
            self.data = mujoco.MjData(self.model)
            self.robot = MobileFR3Duo(self.model, self.data)
        else:
            self.model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
            self.data = mujoco.MjData(self.model)
        self.rod = self.model.body("rod").id
        self.eyelets = np.array([self.model.body(name).id for name in EYELETS])
        node_xy = self.model.body_pos[self.model.flex_vertbodyid, :2]
        self._seat_ids = [self.model.geom(f"{side}_bracket_seat").id for side in ("left", "right")]
        self.control_steps = round(CONTROL_DT / self.model.opt.timestep)
        if not np.isclose(self.control_steps * self.model.opt.timestep, CONTROL_DT):
            raise ValueError("The control period must be a whole number of MuJoCo timesteps")
        edge_distance = node_xy[:, 1].max() - node_xy[:, 1]
        eyelet_x = self.model.body_pos[self.eyelets, 0]
        order = np.lexsort((-node_xy[:, 0], edge_distance))
        self._hem_patches = []
        for first in (0, 2, 4):
            center = eyelet_x[first:first + 2].mean()
            near = np.abs(node_xy[:, 0] - center) <= .038
            # Keep fixed material points so the oracle can track a folded or moving hem.
            self._hem_patches.append(order[(near & (edge_distance <= .021))[order]])
        self.reset()

    def reset(self):
        mujoco.mj_resetData(self.model, self.data)
        if self.robot is not None:
            self.robot.reset()
        mujoco.mj_forward(self.model, self.data)
        return self.data

    def step(self, nstep=1):
        if nstep < 0:
            raise ValueError("nstep must be nonnegative")
        if self.robot is not None:
            for _ in range(nstep):
                self.robot.update_controls()
                mujoco.mj_step(self.model, self.data)
        elif nstep:
            mujoco.mj_step(self.model, self.data, nstep=nstep)
        return self.data

    def clip_action(self, value):
        """Validate and bound the 20 finite numbers received from a controller."""
        if self.robot is None:
            raise ValueError("Control actions require CurtainScene(robot=True)")
        if not isinstance(value, (list, tuple, np.ndarray)) or len(value) != 20:
            raise ValueError("Expected an action with 20 finite numbers")
        if any(not isinstance(x, (int, float, np.integer, np.floating))
               or isinstance(x, (bool, np.bool_)) for x in value):
            raise ValueError("Expected an action with 20 finite numbers")
        action = np.asarray(value, dtype=float)
        if not np.isfinite(action).all():
            raise ValueError("Expected an action with 20 finite numbers")
        limits = self.robot.action_limits()
        return np.clip(action, limits[:, 0], limits[:, 1])

    def apply_action(self, value):
        """Drive the robot for one control period by stepping its actuators."""
        action = self.clip_action(value)
        self.robot.set_base_velocity(*action[:3])
        self.robot.set_lift(action[3])
        self.robot.set_arm("left", action[ARM_SLICES[0]])
        self.robot.set_gripper("left", action[11])
        self.robot.set_arm("right", action[ARM_SLICES[1]])
        self.robot.set_gripper("right", action[19])
        self.step(self.control_steps)
        if any(warning.number for warning in self.data.warning):
            raise RuntimeError(f"MuJoCo warnings: {[warning.number for warning in self.data.warning]}")

    def privileged_state(self, data):
        """Read the oracle's current object geometry from the sampled positions."""
        rotation = data.xmat[self.rod].reshape(3, 3)
        offset = ROD_HALF_LENGTH * rotation[:, 1]
        center = data.xpos[self.rod]
        return {
            "eyelets": dict(centers_world_m=data.xpos[self.eyelets].tolist(),
                            normals_world=data.xmat[self.eyelets].reshape(-1, 3, 3)[:, :, 2].tolist()),
            "rod": dict(endpoints_world_m=[(center - offset).tolist(), (center + offset).tolist()]),
            "cloth_hem": [
                dict(eyelet_pair=[first, first + 1], points_world_m=data.flexvert_xpos[nodes].tolist())
                for first, nodes in zip((0, 2, 4), self._hem_patches, strict=True)
            ],
        }

    def fixture_calibration(self):
        """Static scene geometry shared by all controllers."""
        brackets = {}
        for side, seat in zip(("left", "right"), self._seat_ids, strict=True):
            center = self.model.geom_pos[seat].copy()
            center[2] += self.model.geom_size[seat, 2]
            brackets[side] = dict(slot_center_world_m=center.tolist(),
                                  insertion_direction_world=[0., 0., -1.],
                                  seated_rod_axis_world=[0., 1., 0.])
        return dict(brackets=brackets, rod_length_m=2 * ROD_HALF_LENGTH,
                    eyelet_inner_radius_m=EYELET_INNER_RADIUS)

    @contextmanager
    def rgbd_cameras(self, *, privileged=False):
        """Capture robot feedback and four RGBD views from one physics snapshot.

        Each frame includes uint8 RGB, uint16 optical-axis depth in mm (0
        means invalid), a 3x3 pixel intrinsic matrix and T_world_camera.
        Camera coordinates are optical: x right, y down and z forward.
        """
        if self.robot is None:
            raise ValueError("The four RGBD cameras require CurtainScene(robot=True)")

        from mujoco_robot import DESCRIPTION

        streams = json.loads((DESCRIPTION / "calibration.json").read_text())["streams"]
        model = self.model
        snapshot = mujoco.MjData(model)
        options = mujoco.MjvOption()
        options.geomgroup[3] = 0
        with ExitStack() as stack:
            renderers = {}
            cameras = {}
            for name, (rgb, depth) in RGBD_STREAMS.items():
                index = model.camera(rgb).id
                w, h = map(int, model.cam_resolution[index])
                if (w, h) not in renderers:
                    renderers[w, h] = stack.enter_context(mujoco.Renderer(model, height=h, width=w))
                scale_x, scale_y = [w, h] / model.cam_sensorsize[index]
                fx, fy, px, py = model.cam_intrinsic[index]
                intrinsics = np.array([[fx * scale_x, 0., w / 2 + px * scale_x],
                                       [0., fy * scale_y, h / 2 - py * scale_y],
                                       [0., 0., 1.]])
                limits = tuple(streams[depth]["range_m"]) if depth else GLOBAL_DEPTH_RANGE_M
                cameras[name] = (index, renderers[w, h], intrinsics, limits)

            def capture():
                # mj_step can leave camera poses at the previous position stage.
                mujoco.mj_copyState(model, self.data, snapshot, mujoco.mjtState.mjSTATE_INTEGRATION)
                mujoco.mj_fwdPosition(model, snapshot)
                mujoco.mj_comVel(model, snapshot)
                views = {}
                for name, (index, renderer, intrinsics, (lo, hi)) in cameras.items():
                    renderer.update_scene(snapshot, camera=index, scene_option=options)
                    renderer.disable_depth_rendering()
                    rgb = renderer.render()
                    renderer.enable_depth_rendering()
                    depth = renderer.render()
                    valid = np.isfinite(depth) & (lo <= depth) & (depth <= hi)
                    depth_mm = np.zeros(depth.shape, dtype=np.uint16)
                    depth_mm[valid] = np.rint(1000 * depth[valid]).astype(np.uint16)

                    pose = np.eye(4)
                    pose[:3, :3] = snapshot.cam_xmat[index].reshape(3, 3) * [1., -1., -1.]
                    pose[:3, 3] = snapshot.cam_xpos[index]
                    views[name] = dict(rgb=rgb, depth_mm=depth_mm, K=intrinsics.copy(),
                                       T_world_camera=pose, depth_range_m=(lo, hi))
                frame = dict(time_s=float(snapshot.time), cameras=views, robot_state=self.robot.feedback(snapshot))
                if privileged:
                    frame["privileged"] = self.privileged_state(snapshot)
                return frame

            yield capture

    def measure(self):
        """Evaluate the existing geometric scorer and read actual seat support forces."""
        m, d = self.model, self.data
        mujoco.mj_forward(m, d)
        ordered = np.r_[self.rod, self.eyelets]
        poses = np.column_stack((d.xpos[ordered], d.xquat[ordered][:, [1, 2, 3, 0]]))
        loads = np.zeros(2)
        wrench = np.zeros(6)
        for idx, contact in enumerate(d.contact):
            first, second = map(int, contact.geom)
            if first < 0 or second < 0 or contact.efc_address < 0:
                continue
            if first in self._seat_ids and m.geom_bodyid[second] == self.rod:
                seat, sign = first, 1
            elif second in self._seat_ids and m.geom_bodyid[first] == self.rod:
                seat, sign = second, -1
            else:
                continue
            mujoco.mj_contactForce(m, d, idx, wrench)
            upward = sign * (contact.frame.reshape(3, 3)[:, 2] @ wrench[:3])
            loads[self._seat_ids.index(seat)] += max(float(upward), 0.)
        clear = self.robot is None or self.robot.grippers_clear(self.rod, ROD_HALF_LENGTH, self.eyelets)
        result = score_curtain(poses[0], poses[1:], rod_half_length=ROD_HALF_LENGTH, eyelet_inner_radius=EYELET_INNER_RADIUS,
                               hook_half_span=.3395, hook_thickness=.010, bracket_loads=loads, grippers_clear=clear)
        result["bracket_loads_n"] = loads.tolist()
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robot", action="store_true", help="load the mobile FR3 Duo with wheel drive")
    parser.add_argument("--headless", action="store_true", help="step and print scene state")
    parser.add_argument("--steps", type=int, default=120, help="physics steps before a headless report or preview")
    parser.add_argument("--preview", type=Path, help="save a snapshot instead of opening the viewer")
    parser.add_argument("--camera", default="overview", help="named scene or robot camera for --preview")
    parser.add_argument("--rgbd-preview", type=Path, metavar="DIR", help="save all four RGBD views and calibration")
    args = parser.parse_args()
    if args.steps < 0:
        parser.error("--steps must be nonnegative")
    scene = CurtainScene(robot=args.robot or args.rgbd_preview is not None)
    model, data = scene.model, scene.data
    if args.headless or args.preview or args.rgbd_preview:
        scene.step(args.steps)
        result = scene.measure()
        if any(warning.number for warning in data.warning):
            raise RuntimeError(f"MuJoCo warnings: {[warning.number for warning in data.warning]}")
        if args.preview:
            from PIL import Image

            option = mujoco.MjvOption()
            option.geomgroup[3] = 0
            camera = model.camera(args.camera).id
            dimensions = model.cam_resolution[camera]
            width, height = dimensions if min(dimensions) > 1 else (1280, 800)
            with mujoco.Renderer(model, height=int(height), width=int(width)) as renderer:
                renderer.update_scene(data, camera=args.camera, scene_option=option)
                Image.fromarray(renderer.render()).save(args.preview)
        if args.rgbd_preview:
            from PIL import Image

            directory = args.rgbd_preview
            directory.mkdir(parents=True, exist_ok=True)
            with scene.rgbd_cameras() as capture:
                frames = capture()
            for name, view in frames["cameras"].items():
                for kind in ("rgb", "depth_mm"):
                    filename = f"{name}-{kind}.png"
                    Image.fromarray(view[kind]).save(directory / filename)
                    view[kind] = filename
                for key in ("K", "T_world_camera"):
                    view[key] = view[key].tolist()
            frames["robot_state"] = frames["robot_state"].tolist()
            (directory / "calibration.json").write_text(json.dumps(frames, indent=2) + "\n")
        if scene.robot:
            result["robot"] = scene.robot.state()
        print(json.dumps({"sim_time_s": float(data.time),
                          "rod_position_m": data.xpos[scene.rod].tolist(),
                          "eyelet_positions_m": data.xpos[scene.eyelets].tolist(), **result}))
    else:
        from mujoco import viewer

        viewer.launch(model, data)


if __name__ == "__main__":
    main()
