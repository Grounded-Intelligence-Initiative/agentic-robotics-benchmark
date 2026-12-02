"""Maintainers' tool: write environment/setup/payload/given/geometry.json from sat_sim's constants (nominal geometry
only: no client's hidden values).

    python3 review/make_given.py ../environment/setup/payload/given/geometry.json"""

import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import sat_sim as S  # noqa: E402


def main():
    struts = []
    for k in range(8):
        a = math.radians(22.5 + 45 * k)
        struts.append({"from": [-0.80, round(0.45 * math.cos(a), 4), round(0.45 * math.sin(a), 4)],
                       "to": [S.RING_X + 0.01, round(S.RING_R * math.cos(a), 4), round(S.RING_R * math.sin(a), 4)],
                       "radius": 0.008})
    g = {
        "units": "m, rad, kg; frames right-handed; quaternions w x y z",
        "servicer": {
            "body": {"shape": "box", "half_size": [S.S_HALF] * 3, "mass": 600.0, "inertia_diag": [256.0] * 3,
                     "note": "the servicer frame's origin is the box centre; +x faces the client at the start"},
            "thrusters": {"force_max_N": S.THR_F, "moment_max_Nm": S.THR_T, "fuel_Ns": S.FUEL0,
                          "fuel_per_moment": "1 N m s of moment costs 1.25 N s of fuel",
                          "duty_quantum_s": S.DT},
            "arm": {
                "base_in_servicer": [float(x) for x in S.ARM_BASE],
                "chain": [
                    {"joint": "j1", "axis": [0, 0, 1], "offset_from_parent": [0, 0, 0]},
                    {"joint": "j2", "axis": [0, 1, 0], "offset_from_parent": [0, 0, S.L_SH], "range": [-2.4, 2.4]},
                    {"joint": "j3", "axis": [0, 0, 1], "offset_from_parent": [0, 0, 0]},
                    {"joint": "j4", "axis": [0, 1, 0], "offset_from_parent": [0, 0, S.L_UP], "range": [-2.7, 2.7]},
                    {"joint": "j5", "axis": [0, 0, 1], "offset_from_parent": [0, 0, 0]},
                    {"joint": "j6", "axis": [0, 1, 0], "offset_from_parent": [0, 0, S.L_FO], "range": [-2.3, 2.3]},
                    {"joint": "j7", "axis": [0, 0, 1], "offset_from_parent": [0, 0, S.L_WR]},
                ],
                "tool_point_in_wrist": [0, 0, S.L_TCP],
                "joint_torque_max_Nm": [float(x) for x in S.TRQ],
                "start_joints": [0.0, 0.2, 0.0, 2.0, 0.0, 0.9, 0.0],
                "gripper": {"finger_gap_open": 0.09, "finger_gap_closed": 0.044,
                            "fingers_along": "wrist +y; the fingers close across the ring tube"},
                "servo_gains": {k: {"kp": v[0], "kv": v[1], "wrist_joints_j5_j7_scale": 0.3}
                                for k, v in S.GAINS.items()},
            },
            "tool_caddy_in_servicer": [float(x) for x in S.CADDY],
            "berth_ring_centre_in_servicer": [float(x) for x in S.BERTH],
            "cameras": {
                "navL": {"pos_in_servicer": [S.S_HALF + 0.01, S.STEREO_B / 2, 0.3], "look": [1, 0, 0],
                         "image_right": [0, -1, 0], "image_up": [0, 0, 1], "fovy_deg": S.NAV_FOVY},
                "navR": {"pos_in_servicer": [S.S_HALF + 0.01, -S.STEREO_B / 2, 0.3], "look": [1, 0, 0],
                         "image_right": [0, -1, 0], "image_up": [0, 0, 1], "fovy_deg": S.NAV_FOVY},
                "wristL": {"pos_in_wrist": [0.06, -S.WRIST_B / 2, 0.08], "look": [0, 0, 1],
                           "image_right": [0, 1, 0], "image_up": [1, 0, 0], "fovy_deg": S.WRIST_FOVY},
                "wristR": {"pos_in_wrist": [0.06, S.WRIST_B / 2, 0.08], "look": [0, 0, 1],
                           "image_right": [0, 1, 0], "image_up": [1, 0, 0], "fovy_deg": S.WRIST_FOVY},
                "image": {"width": 320, "height": 240, "channels": 1, "bits": 8},
                "floodlight": {"pos_in_servicer": [S.S_HALF + 0.02, 0, 0.3], "dir": [1, 0, 0], "cutoff_deg": 35},
                "wrist_light": {"pos_in_wrist": [0.07, 0, 0.08], "dir": [0, 0, 1], "cutoff_deg": 45},
            },
        },
        "client": {
            "note": "client frame: nominal geometric frame (the bus box's centre); the centre of mass is near it, "
                    "within 6 cm, hidden per client",
            "bus": {"shape": "box", "half_size": [0.8, 0.6, 0.6], "surface": "blanket (textured)"},
            "adapter_ring": {"centre": [S.RING_X, 0, 0], "axis": [1, 0, 0], "radius": S.RING_R, "tube_radius": S.RING_T,
                             "struts": struts},
            "mast": {"shape": "capsule", "from": [0, 0.6, -0.2], "to": [0, 0.85, -0.2], "radius": 0.03},
            "dish": {"shape": "cylinder", "centre": [0, 0.87, -0.2], "axis": [0, 1, 0], "radius": 0.35,
                     "half_height": 0.02},
            "instrument_box": {"shape": "box", "centre": [0.35, 0.15, 0.72], "half_size": [0.2, 0.2, 0.12]},
            "nozzle_cluster": {"shape": "cylinder", "centre": [0.88, -0.25, -0.25], "axis": [1, 0, 0],
                               "radius": 0.18, "half_height": 0.08},
            "flap": {"hinge_line": {"x": S.HINGE_X, "z": float(S.VALVE[2]) + 0.002, "axis": [0, -1, 0]},
                     "length_to_tab": S.FLAP_L, "half_width": 0.1, "tab": [S.HINGE_X + S.FLAP_L, 0, float(S.VALVE[2]) + 0.008],
                     "opens_about_hinge_by_rad": "peeled free past 0.45 rad"},
            "fill_valve": {"axis_point": [float(x) for x in S.VALVE], "axis": [0, 0, 1],
                           "outer_cap": {"radius": 0.04, "height": 0.04, "thread_turns": S.N_TURNS["co"],
                                         "stated_seat_torque_Nm": S.T_SPEC["co"]},
                           "inner_cap": {"radius": 0.02, "height": 0.02, "thread_turns": S.N_TURNS["ci"],
                                         "stated_seat_torque_Nm": S.T_SPEC["ci"]},
                           "port": "at the axis point, under the inner cap"},
        },
    }
    with open(sys.argv[1], "w") as f:
        json.dump(g, f, indent=1)
        f.write("\n")


if __name__ == "__main__":
    main()
