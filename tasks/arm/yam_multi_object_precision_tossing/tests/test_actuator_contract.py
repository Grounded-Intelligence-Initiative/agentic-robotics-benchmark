"""Public actuator calibration must predict the actual control and compiled limits."""
import json
from pathlib import Path

import mujoco as mj
import numpy as np
import pytest

from workcell import ArenaRound


@pytest.fixture
def world():
    arena = ArenaRound(17)
    try:
        yield arena
    finally:
        arena.close()


def specification():
    path = Path(__file__).parents[1] / 'environment/public_kit/robot_actuators.json'
    assert path.is_file(), 'The controller needs public actuator calibration'
    return json.loads(path.read_text())


@pytest.mark.parametrize('side', ['left', 'right'])
def test_public_model_predicts_drive_and_saturated_torques(world, side):
    spec = specification()
    arm, data = world.arms[side], world.data
    dt = spec['control_timestep_s']
    assert dt == world.model.opt.timestep
    limits = np.array(spec['joints']['reference_rate_limit_rad_s']) * dt
    start = arm['ref'].copy()
    delta = limits * np.array([2, -.5, .25, -2, 3, -3])
    data.qvel[arm['dof']] = [.2, -.1, .3, -.2, .1, -.3]
    mj.mj_forward(world.model, data)
    expected_ref = start + np.minimum(np.maximum(delta, -limits), limits)
    expected_torque = (np.array(spec['joints']['kp_nm_rad']) *
                       (expected_ref - data.qpos[arm['qpos'][:6]]) -
                       np.array(spec['joints']['kd_nm_s_rad']) * data.qvel[arm['dof']] +
                       data.qfrc_bias[arm['dof']])
    world.drive(arm, start + delta, .019)
    np.testing.assert_allclose(arm['ref'], expected_ref, atol=1e-14)
    np.testing.assert_allclose(data.ctrl[arm['drive'][:6]], expected_torque, atol=1e-12)
    assert data.ctrl[arm['drive'][6]] == .019
    torque_limits = np.array(spec['joints']['torque_limit_nm'])
    data.ctrl[arm['drive'][:6]] = torque_limits * [2, -2, 3, -3, 4, -4]
    mj.mj_forward(world.model, data)
    np.testing.assert_allclose(data.actuator_force[arm['drive'][:6]],
                               torque_limits * [1, -1, 1, -1, 1, -1])
    np.testing.assert_allclose(world.model.dof_damping[arm['dof']],
                               spec['joints']['damping_nm_s_rad'])
    np.testing.assert_allclose(world.model.dof_armature[arm['dof']],
                               spec['joints']['armature_kg_m2'])


@pytest.mark.parametrize('side', ['left', 'right'])
def test_public_gripper_model_matches_compiled_servo(world, side):
    spec = specification()['gripper']
    arm, model, data = world.arms[side], world.model, world.data
    actuator = arm['drive'][6]
    np.testing.assert_allclose(model.actuator_ctrlrange[actuator], spec['half_gap_range_m'])
    np.testing.assert_allclose(model.dof_damping[arm['finger_dof']], spec['damping_n_s_m'])
    np.testing.assert_allclose(model.dof_armature[arm['finger_dof']], spec['armature_kg'])
    for offset in (-.001, .001, -.02, .02):
        data.ctrl[actuator] = data.qpos[arm['qpos'][6]] + offset
        mj.mj_forward(model, data)
        force = spec['kp_n_m'] * (data.ctrl[actuator] - data.actuator_length[actuator])
        force -= spec['kv_n_s_m'] * data.actuator_velocity[actuator]
        assert data.actuator_force[actuator] == pytest.approx(
            np.clip(force, -spec['force_limit_n'], spec['force_limit_n']))
    joint1, joint2 = (model.joint(f'{side}_{name}').id for name in spec['coupled_joints'])
    eq = np.flatnonzero((model.eq_type == mj.mjtEq.mjEQ_JOINT) &
                       (model.eq_obj1id == joint1) & (model.eq_obj2id == joint2))
    assert len(eq) == 1
    np.testing.assert_allclose(model.eq_data[eq[0], :5], [0, 1, 0, 0, 0])
