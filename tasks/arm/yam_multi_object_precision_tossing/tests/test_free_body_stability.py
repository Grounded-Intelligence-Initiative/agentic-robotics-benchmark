"""Regress unforced rotational energy growth and the observed ring failure."""
import json
from pathlib import Path

import mujoco as mj
import numpy as np
import pytest

from workcell import ArenaRound, check_physics


PIECES = [f"left_item{i}" for i in range(6)] + [
    "right_wood_play_piece",
    *[f"right_{kind}_{size}_play_piece"
      for kind in ("ring", "slot") for size in ("small", "medium", "large")],
]


@pytest.mark.parametrize("name", PIECES)
def test_unforced_piece_does_not_gain_rotational_energy(name):
    """Catch a scene integrator that injects energy into spinning task objects."""
    world = ArenaRound(17)
    try:
        model, data = world.model, world.data
        body = world.items[name].body
        joint = model.body_jntadr[body]
        qpos, dof = model.jnt_qposadr[joint], model.jnt_dofadr[joint]
        geoms = np.flatnonzero(model.geom_bodyid == body)
        model.opt.gravity[:] = 0
        model.geom_contype[geoms] = 0
        model.geom_conaffinity[geoms] = 0
        data.qpos[qpos:qpos + 3] = [0, 0, 10]
        data.qvel[dof:dof + 6] = [0, 0, 0, 50, 30, 40]
        mj.mj_forward(model, data)

        def rotational_energy():
            velocity = np.empty(6)
            mj.mj_objectVelocity(model, data, mj.mjtObj.mjOBJ_BODY,
                                 body, velocity, 0)
            omega = data.ximat[body].reshape(3, 3).T @ velocity[:3]
            return .5 * np.dot(model.body_inertia[body] * omega, omega)

        initial = rotational_energy()
        for _ in range(round(6 / model.opt.timestep)):
            mj.mj_step(model, data)
            check_physics(data)
            # No forces or contacts can supply energy; allow 1% roundoff margin.
            assert rotational_energy() <= initial * 1.01
    finally:
        world.close()


def test_observed_perturbed_reference_ring_failure_remains_finite():
    """Replay seed 2's actual four actions, formerly BADQACC at 21.814 s."""
    case = json.loads((Path(__file__).parent / "fixtures" /
                       "ring_divergence_actions.json").read_text())
    world = ArenaRound(case["seed"])
    try:
        for action in case["actions"]:
            world.step(action)
        assert world.data.time == pytest.approx(24)
        assert np.isfinite(world.data.qpos).all()
        assert np.isfinite(world.data.qvel).all()
    finally:
        world.close()
