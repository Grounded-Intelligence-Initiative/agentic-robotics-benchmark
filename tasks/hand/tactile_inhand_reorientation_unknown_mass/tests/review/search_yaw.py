"""Find a replayable 90 degree yaw using position commands and physical contact."""

import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from spike import Hand, PEAK_TIP_LIMIT, REST_TICKS, SETTLE_TICKS, SHAPES, TIPS, angle


NEUTRAL = np.zeros(16)
STATE = mj.mjtState.mjSTATE_INTEGRATION


def candidate_poses(hand, rng):
    options = []
    initial = hand.data.qpos.copy()
    for finger, tip_name in enumerate(TIPS):
        start = 4 * finger
        indices = slice(start, start + 4)
        targets = rng.uniform(*hand.model.actuator_ctrlrange[indices].T, size=(6000, 4))
        tip = hand.data.geom(tip_name)
        for target in targets:
            hand.data.qpos[indices] = target
            mj.mj_kinematics(hand.model, hand.data)
            x, y, z = tip.xpos - hand.object_pos
            if abs(x) < 0.052 and abs(y) < 0.044 and -0.010 < z < 0.043:
                options.append((indices, target))
        hand.data.qpos[:] = initial
    mj.mj_forward(hand.model, hand.data)
    return options


def snapshot(hand):
    state = np.empty(mj.mj_stateSize(hand.model, STATE))
    mj.mj_getState(hand.model, hand.data, state, STATE)
    return state


def replay(hand, state, commands):
    mj.mj_setState(hand.model, hand.data, state, STATE)
    mj.mj_forward(hand.model, hand.data)
    overload_ticks = np.zeros(4, dtype=int)
    for command in commands:
        hand.step(command)
        overload_ticks = np.where(hand.pad_loads() > PEAK_TIP_LIMIT, overload_ticks + 1, 0)
        if not hand.in_workspace() or np.any(overload_ticks > 3):
            return False
    return hand.supported()


def stroke(rng, hand, indices, pose):
    reach = NEUTRAL.copy()
    reach[indices] = pose
    sweep = reach.copy()
    sweep[indices] = np.clip(pose + rng.normal(0, 0.25, size=4),
                             *hand.model.actuator_ctrlrange[indices].T)
    return np.concatenate((
        np.linspace(NEUTRAL, reach, 14)[1:],
        np.linspace(reach, sweep, 10)[1:],
        np.linspace(sweep, NEUTRAL, 15)[1:],
        np.zeros((17, 16)),
    ))


def search(source, shape, seed, trials, rounds):
    hand = Hand(source, shape)
    rng = np.random.default_rng(seed)
    for _ in range(SETTLE_TICKS):
        hand.step(NEUTRAL)
    pose = hand.pose.copy()
    for _ in range(REST_TICKS):
        hand.step(NEUTRAL)
    start = snapshot(hand)
    target = np.empty(4)
    mj.mju_mulQuat(target, np.array([2**-0.5, 0, 0, 2**-0.5]), pose[3:])
    commands = []
    best_error = float(angle(target, hand.object_quat))
    best_cost = best_error
    for round_id in range(rounds):
        mj.mj_setState(hand.model, hand.data, start, STATE)
        poses = candidate_poses(hand, rng)
        best_commands = None
        for _ in range(trials):
            indices, joints = poses[rng.integers(len(poses))]
            proposal = stroke(rng, hand, indices, joints)
            if not replay(hand, start, proposal):
                continue
            error = float(angle(target, hand.object_quat))
            # Prefer ending over the palm centre so the next finger can still reach.
            cost = error + 8 * np.linalg.norm(hand.object_pos[:2] - pose[:2])
            if cost < best_cost:
                best_cost = cost
                best_error = error
                best_commands = proposal
                if best_error <= 0.12:
                    break
        if best_commands is not None:
            replay(hand, start, best_commands)
            start = snapshot(hand)
            commands.extend(best_commands.tolist())
        print(json.dumps({"shape": shape, "round": round_id + 1, "best_error_rad": best_error,
                          "command_ticks": len(commands)}), flush=True)
        if best_error <= 0.12:
            break
    return commands


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("menagerie_hand", type=lambda path: Path(path).resolve())
    parser.add_argument("shape", choices=SHAPES)
    parser.add_argument("commands", type=Path)
    parser.add_argument("--seed", type=int, default=2501)
    parser.add_argument("--trials", type=int, default=180)
    parser.add_argument("--rounds", type=int, default=4)
    args = parser.parse_args()
    commands = search(args.menagerie_hand, args.shape, args.seed, args.trials, args.rounds)
    args.commands.write_text(json.dumps(commands) + "\n")


if __name__ == "__main__":
    main()
