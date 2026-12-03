# Install a six-eyelet curtain

A Mobile FR3 Duo starts on the ground beside a residential window, facing the assembly area to the right of the window. A curtain with six steel eyelets and its separate rod lie on the ground. Two wall brackets are already mounted above the window.

Thread the rod through consecutive eyelets starting from either end of the curtain. Alternate the entry face at each eyelet. Carry the assembly to the window, raise the lift, lower the rod into both brackets, and withdraw both grippers. Keep the curtain threaded on the rod between the brackets.

The robot, rod, curtain and brackets have the same initial configuration in every practice and evaluation rollout.

## Deliverable

Write a self-contained controller in `/home/user/submission/` with `run.sh` as its entry point. The verifier runs `bash run.sh` from that directory. Keep diagnostics on stderr. Stdout carries one protocol response per line.

Print `READY` within 32 seconds of launch. Then read JSON requests from stdin.

| Request | Reply |
|---|---|
| `{"type":"reset"}` | `{"ok":true}` after clearing episode state |
| `{"type":"act","t":0,"obs":{...}}` | `{"action":[...]}` with exactly 20 finite numbers, or `{"done":true}` to end the episode |
| `{"type":"close"}` | `{"ok":true}` and exit |

The control period is 0.05 simulated seconds. The episode allows up to 7,200 control steps (360 simulated seconds). Reply to `reset` and each `act` within 8 seconds of wall-clock time.

Reply with `{"done":true}` once the robot has released the rod and the scene has settled. The verifier scores the current scene immediately and sends `close`. Keep the controller running until it receives that request. An episode that reaches 7,200 actions is scored on the scene after the last action.

## Observations

Each observation contains one timestamp, robot feedback, and four synchronized RGBD views.

| Field | Content |
|---|---|
| `time_s` | Elapsed simulated seconds at the control boundary. |
| `robot_state` | A flat array of 40 measured numbers. |
| `cameras` | An object with `head`, `left_wrist`, `right_wrist`, and `global` views. |

Each view includes `rgb` and `depth_mm` as base64-encoded RGB and 16-bit grayscale PNGs. Depth is optical-axis distance in millimetres. Zero means no valid return. The view also supplies its pixel intrinsics `K`, the optical-frame pose `T_world_camera`, and `depth_range_m`. Resolution is 640 × 360 at the head, 424 × 240 at each wrist, and 960 × 720 at the fixed scene camera.

The first 20 values of `robot_state` are positions. The next 20 values are velocities, in the same order.

| Position indices | Velocity indices | Feedback |
|---|---|---|
| 0–2 | 20–22 | World-frame chassis `x, y, yaw` in m, m, rad, and chassis-frame `vx, vy, omega` in m/s, m/s, rad/s |
| 3 | 23 | Lift height in m and speed in m/s |
| 4–10 | 24–30 | Left arm joint angles in rad and angular velocities in rad/s |
| 11 | 31 | Left gripper opening in m and opening speed in m/s |
| 12–18 | 32–38 | Right arm joint angles in rad and angular velocities in rad/s |
| 19 | 39 | Right gripper opening in m and opening speed in m/s |

Use the camera observations to locate the rod and curtain. The fixed bracket geometry is available in `/home/user/given/scene_calibration.json`.

## Actions

Send twenty **targets** in this order. The simulator applies them through the actuators for the next 0.05 simulated seconds.

| Indices | Target | Range |
|---|---|---|
| 0–2 | Chassis forward speed, leftward speed, and yaw rate | ±0.70 m/s per translation axis, ±1.94 rad/s yaw rate |
| 3 | Lift height, m | 0–0.827 m |
| 4–10 | Left arm joint angles 1–7, rad | Joint limits in the URDF |
| 11 | Left gripper opening, m | 0–0.085 m |
| 12–18 | Right arm joint angles 1–7, rad | Joint limits in the URDF |
| 19 | Right gripper opening, m | 0–0.085 m |

Positive chassis commands mean forward, left, and counterclockwise as viewed from above. The steering and drive actuators track the requested twist. When the wheel speed limit binds, both wheel targets scale together. Use zero for all three chassis targets to stop driving. To hold an arm, gripper or lift target, send the same target again.

## Robot model and calibration

- `/home/user/given/mobile_fr3_duo.urdf` contains the kinematic tree of the simulated FR3 Duo. For each arm use `<side>_fr3v2_1_link0` as the arm base, `<side>_fr3v2_1_link8` as the flange, and `<side>_tcp` as the nominal grasp frame between the gripper fingers. Use the matching left or right joint names in the URDF. The base is planar and is controlled separately.
- `/home/user/given/calibration.json` gives the transforms from the chassis `base_link` to the lift carriage at zero height and from the carriage to each arm base. The URDF's `franka_spine_vertical_joint` gives the height-dependent transform.
- The calibration file gives the intrinsics and parent-to-camera transform for each stream. Optical frames use +X right, +Y down and +Z forward. Chassis coordinates use +X forward, +Y left and +Z up. All transforms are row-major 4 × 4 matrices, with `p_parent = T_parent_child @ p_child`. Camera frames attached to the lift or arms move with their URDF parents.
- `/home/user/given/scene_calibration.json` gives the two bracket slot centers, insertion directions, and seated rod direction in the world frame. It also provides the rod length and eyelet opening radius.

### Optional inverse kinematics

The environment includes `fr3_ik`, a Python helper that converts a chosen gripper TCP pose into seven joint targets using measured robot feedback. The chassis frame (`frame="base"`, corresponding to `base_link`) gives both arms a common coordinate system with +X forward, +Y left and +Z up. Use `frame="carriage"` for targets attached to the moving lift carriage (`franka_spine_mounting_point`) or `frame="world"` for world poses. Supply the frame explicitly when constructing a target.

```python
from fr3_ik import FR3IK

ik = FR3IK("/home/user/given/mobile_fr3_duo.urdf", "/home/user/given/calibration.json")
# Update from the current act request before computing targets.
ik.observe(obs)
target = ik.tcp_pose("left", frame="base")
target[2, 3] += 0.02
action[4:11] = ik.solve("left", target, frame="base").tolist()
```

Create the helper once and refresh it with each observation. The target is a rigid 4 × 4 transform from the TCP to the selected frame. The helper raises `IKError` when it cannot meet the target within tolerance. Your controller chooses the targets, collision-free waypoints, and how quickly to command them.

Run a short rollout with `python3 /opt/curtain/practice.py /home/user/submission 120`. The practice run uses the evaluation layout, observations and action interpretation. Adjust the number of steps as needed.

## Scoring

The final scene determines the score. Starting from each end of the rod, count the consecutive threaded eyelets starting at a curtain end, with adjacent eyelets and alternating faces. Stop at the first violation and keep the larger of the two counts. Each counted eyelet is worth 0.1, up to 0.6.

Installation adds 0.4 when each bracket supports the rod with at least 0.2 N of upward force, each fingertip is at least 5 cm from the rod's axis segment, every eyelet center and every cloth mesh vertex, and at least one threaded eyelet remains between the brackets. A full score requires all six correctly threaded eyelets and successful installation.
