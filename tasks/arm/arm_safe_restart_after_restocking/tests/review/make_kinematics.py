"""Generate the public kinematics helper `docs/kinematics.py`: the byte-exact
extract of restartsim.py's public functions and constants, as the spec
promises. Used by parity_check (regenerate + compare) and to write the file.

    python make_kinematics.py <out.py>
"""

import ast
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
TASK = os.path.dirname(HERE)
SIM = os.path.join(TASK, "restartsim.py")

# public surface: constants and defs the spec publishes
CONSTS = ["DT", "DH_NOM", "TOOL_LEN", "CAPS_R", "HELD_R", "HELD_OFF",
          "CAM_MOUNT", "CAM_TILT", "CAM_W", "CAM_H", "CAM_F", "CAM_RANGE",
          "PLANT_RANGES", "KNOCK_POS", "KNOCK_ROT", "MOVING",
          "PERSON_V_MAX", "PERSON_REACH_Y", "PERSON_Z_MAX",
          "SEP_C", "SEP_TR", "SEP_A", "MAX_OBJECT_HEIGHT",
          "_PARK_ARM_CACHE", "Q_SEED"]
DEFS = ["frames", "flange", "tool_tip", "held_point", "capsule_points",
        "cam_pose", "pixel_rays", "decode_depth", "_rot",
        "separation", "sphere_box_gap", "box_box_gap", "_box_frame",
        "static_clearance", "ik_free", "ik_seed", "_park_arm",
        "object_box"]


def build(sim_path=SIM):
    src = open(sim_path).read()
    tree = ast.parse(src)
    lines = src.splitlines(keepends=True)
    parts = ['''"""Public kinematics and camera model for the wrist-camera cell.

Byte-identical extract of the simulator's public interface: nominal forward
kinematics, the arm's collision capsules (with the held-part sphere), the
nominal wrist-camera pose, the pixel-ray convention and depth decoding.
Generated from restartsim.py by tests/review/make_kinematics.py; anything not
listed here is NOT part of the public contract.
"""

import base64
import math

import numpy as np
from scipy.optimize import least_squares

''']
    for node in tree.body:
        if isinstance(node, ast.Assign):
            names = []
            for t in node.targets:
                if isinstance(t, ast.Name):
                    names.append(t.id)
                elif isinstance(t, ast.Tuple):
                    names.extend(e.id for e in t.elts
                                 if isinstance(e, ast.Name))
            if names and all(n in CONSTS for n in names):
                parts.append("".join(lines[node.lineno - 1:node.end_lineno]))
        elif isinstance(node, (ast.FunctionDef,)) and node.name in DEFS:
            parts.append("".join(lines[node.lineno - 1:node.end_lineno]))
    return "".join(p if p.endswith("\n") else p + "\n"
                   for p in parts).replace("\n\n\n", "\n\n")


def main():
    out = build(sys.argv[2] if len(sys.argv) > 2 else SIM)
    with open(sys.argv[1], "w") as fh:
        fh.write(out)
    print("wrote", sys.argv[1])
    return 0


if __name__ == "__main__":
    sys.exit(main())
