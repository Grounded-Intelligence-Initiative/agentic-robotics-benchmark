# Third-party material in this task

| what | where | source | licence |
|---|---|---|---|
| Wonik Allegro right hand (MJCF `right_hand.xml` and the 11 STL meshes it uses) | `environment/cell/wonik_allegro/`, byte copy in `tests/wonik_allegro/` | MuJoCo Menagerie, https://github.com/google-deepmind/mujoco_menagerie, folder `wonik_allegro`, commit eea4c7431b63da8278b0ff31638e0b0e941cec0e | BSD-2-Clause (Copyright (c) 2016, SimLab), `LICENSE` alongside |
| Franka Emika Panda arm without its gripper (MJCF `panda_nohand.xml` and the meshes it uses) | `environment/cell/franka_emika_panda/`, byte copy in `tests/franka_emika_panda/` | MuJoCo Menagerie, same repository and commit, folder `franka_emika_panda` | Apache-2.0, `LICENSE` alongside |

Changes to the Panda files (Apache-2.0 section 4(b) notice): the visual meshes were converted from OBJ to binary STL
(same vertex positions and triangles, about a sixth of the size; the OBJ vertex normals are not carried over, MuJoCo
recomputes them), and `panda_nohand.xml` refers to the `.stl` names instead of the `.obj` ones; the collision meshes
and everything else are unmodified.

Changes made by the cell at load time (the files above are not touched): the hand's palm is attached to the arm's
flange through a short adapter and a stiff weld; every hand and arm body is gravity-compensated; the hand's 16 position
actuators get stiffness 2 N m/rad and a 0.8 N m torque limit, and the finger joints' damping is lowered from 0.1 to
0.03 N m s/rad (a fast catching hand); the arm's actuators and keyframes are removed and its joints are driven
kinematically by the cell (inverse kinematics within Franka's published joint and end-effector limits); the arm's
collision meshes touch only the tool.

The tools, the scene and the cell are this task's own.
