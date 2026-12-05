"""Scoring events follow simulated time across action and selection boundaries."""
import numpy as np
import pytest
import workcell
from workcell import ArenaRound


def scripted_world(monkeypatch, phases, mode='wood', speed=0.):
    world = ArenaRound(17)
    item = next(x for x in world.items.values()
                if (x.mode == 'wood' if mode == 'wood' else x.variant == mode))
    arm = world.arms[item.arm]
    pads = arm['pads']
    receiver = world.model.geom(item.target).id
    monkeypatch.setattr(workcell, 'DURATION', .1)
    monkeypatch.setattr(world, 'drive', lambda *args: None)
    monkeypatch.setattr(world, 'geometry_ok', lambda candidate: True)
    monkeypatch.setattr(world, 'valid_receiver', lambda candidate, neighbors: neighbors == {receiver})

    def physics(model, data):
        data.time = round(data.time + workcell.DT, 9)
        data.xpos[item.body] = [0., 0., workcell.TABLE_HEIGHT + .2]
        data.qpos[arm['qpos'][0]] = speed * data.time

    def contacts(candidate):
        if candidate is not item:
            return set()
        state = next((state for end, state in phases if world.data.time <= end + 1e-9), 'receiver')
        return {'grip': set(pads), 'one-pad': {min(pads)}, 'air': set(),
                'receiver': {receiver}, 'wrong': {-999}}[state]

    monkeypatch.setattr(workcell.mj, 'mj_step', physics)
    monkeypatch.setattr(world, 'contacts', contacts)
    return world, item


def hold(world, item):
    arm = world.arms[item.arm]
    q = world.data.qpos[arm['qpos'][:6]]
    row = [0., *q, arm['jaw']]
    world.step({'arm': item.arm, 'item': item.id, 'waypoints': [row, [.1, *row[1:]]]})


@pytest.mark.parametrize('next_selection', ['same', 'same-arm-other', 'other-arm'])
def test_flight_and_receiver_contact_cross_actions(monkeypatch, next_selection):
    world, item = scripted_world(monkeypatch, [(.08, 'grip'), (.32, 'air')])
    try:
        hold(world, item)
        if next_selection == 'same':
            selected = item
        else:
            selected = next(x for x in world.items.values() if x is not item and
                            ((x.arm == item.arm) == (next_selection == 'same-arm-other')))
        for _ in range(3):
            hold(world, selected)
        assert world.scored(item)
        assert item.attempts == (4 if selected is item else 1)
    finally:
        world.close()


@pytest.mark.parametrize('phases,expected', [
    ([(.08, 'wrong'), (.12, 'grip'), (.34, 'air')], True),
    ([(.09, 'grip'), (.11, 'one-pad'), (.34, 'air')], True),
    ([(.08, 'wrong'), (.112, 'grip'), (.34, 'air')], False),
    ([(.08, 'wrong'), (.12, 'grip'), (.28, 'air')], False),
    ([(.08, 'grip'), (.32, 'air'), (1., 'wrong')], False),
    ([(.08, 'grip'), (.15, 'air'), (.20, 'grip'), (.30, 'air')], False),
])
def test_hold_release_window_and_negative_cases(monkeypatch, phases, expected):
    world, item = scripted_world(monkeypatch, phases)
    try:
        for _ in range(4):
            hold(world, item)
        assert world.scored(item) is expected
    finally:
        world.close()


@pytest.mark.parametrize('color,speed', [('orange', 2.), ('yellow', -2.)])
def test_lateral_sweep_uses_continuous_history(monkeypatch, color, speed):
    world, item = scripted_world(monkeypatch, [(.144, 'grip'), (.23, 'air')], color, speed)
    try:
        for _ in range(3):
            hold(world, item)
        assert world.scored(item)
    finally:
        world.close()


@pytest.mark.parametrize('color', ['blue', 'violet'])
@pytest.mark.parametrize('clears_net', [True, False])
def test_net_crossing_persists_until_landing(monkeypatch, color, clears_net):
    world, item = scripted_world(monkeypatch, [(.08, 'grip'), (.24, 'air')], color)
    net = world.model.geom(f'left_net_{color}')
    plane = world.data.geom(net.id)
    axes, origin = plane.xmat.reshape(3, 3).copy(), plane.xpos.copy()
    advance = workcell.mj.mj_step

    def physics(model, data):
        advance(model, data)
        height = .2 + 2. * max(0., data.time - .08)
        data.xpos[item.body] = origin + axes[:, 0] * (data.time - .19) + [0., 0., height]

    monkeypatch.setattr(workcell.mj, 'mj_step', physics)
    lower_z = net.size[2] + (.01 if clears_net else -.01)
    monkeypatch.setattr(world, 'bounds', lambda *args: (
        np.array([-.01, -.01, lower_z]), np.array([.01, .01, lower_z + .02])))
    try:
        for _ in range(3):
            hold(world, item)
        assert world.scored(item) is clears_net
    finally:
        world.close()


def test_unselected_piece_cannot_earn_incidental_credit(monkeypatch):
    world, item = scripted_world(monkeypatch, [(.08, 'grip'), (.32, 'air')])
    selected = next(x for x in world.items.values() if x is not item)
    try:
        for _ in range(4):
            hold(world, selected)
        assert not world.scored(item)
        assert item.attempts == 0
    finally:
        world.close()


def test_regrasp_of_previous_item_invalidates_old_credit(monkeypatch):
    world, item = scripted_world(monkeypatch, [(.08, 'grip'), (.32, 'air'),
                                              (.4, 'receiver'), (.5, 'grip'), (.54, 'air')])
    selected = next(x for x in world.items.values() if x is not item)
    try:
        for _ in range(4):
            hold(world, item)
        assert world.scored(item)
        for _ in range(3):
            hold(world, selected)
        assert not world.scored(item)
    finally:
        world.close()


def test_real_rgbd_derived_throw_is_invariant_to_scoring_call_boundary(monkeypatch):
    import hashlib
    import json
    from pathlib import Path

    fixture = json.loads((Path(__file__).parent / 'review/fixtures/agp-wood-success.json').read_text())
    check = workcell.check_physics
    outcomes = []
    for split in (False, True):
        digest = hashlib.sha256()

        def checked(data, previous_time=None):
            check(data, previous_time)
            if previous_time is not None:
                for values in (data.qpos, data.qvel, data.qacc, np.array([data.time])):
                    digest.update(values.tobytes())

        monkeypatch.setattr(workcell, 'check_physics', checked)
        monkeypatch.setattr(workcell, 'DURATION', 6.)
        world = ArenaRound(fixture['seed'])
        try:
            world.step(fixture['actions'][0])
            world.observation()
            action = fixture['actions'][1]
            if split:
                # Test instrumentation only: split the unchanged physical command stream
                # while the object is airborne. Production actions remain six seconds.
                boundary = action['waypoints'][-1][0]
                monkeypatch.setattr(workcell, 'DURATION', boundary)
                world.step(action)
                monkeypatch.setattr(workcell, 'DURATION', 6. - boundary)
                final = action['waypoints'][-1][1:]
                world.step({'arm': action['arm'], 'item': action['item'],
                            'waypoints': [[0., *final], [1., *final]]})
            else:
                world.step(action)
            world.observation()
            outcomes.append((world.scored(world.items[action['item']]), digest.hexdigest()))
        finally:
            world.close()
    assert outcomes[0][0] and outcomes[1][0]
    assert outcomes[0][1] == outcomes[1][1]


@pytest.mark.parametrize('reverse', [False, True])
@pytest.mark.parametrize('mutual_contact', [False, True])
def test_simultaneous_landings_do_not_create_order_dependent_support(monkeypatch, reverse, mutual_contact):
    world = ArenaRound(17)
    lower, upper = [x for x in world.items.values() if x.mode == 'sorting'][:2]
    try:
        for item in (lower, upper):
            item.variant = 'orange'
            item.target = lower.target
            item.attempts = 1
            item.in_flight = True
            item.air = 100
            item.lateral_rotation = .3
        neighbors = {lower.id: {world.model.geom(lower.target).id}, upper.id: set(lower.geoms)}
        if mutual_contact:
            neighbors[lower.id].update(upper.geoms)
        monkeypatch.setattr(world, 'contacts', lambda item: neighbors.get(item.id, set()))
        if reverse:
            world.items = dict(reversed(list(world.items.items())))
        world.track_items()
        assert (lower.landed, upper.landed) == ((False, False) if mutual_contact else (True, False))
    finally:
        world.close()


@pytest.mark.parametrize('reverse', [False, True])
def test_regrasped_support_is_not_valid_for_same_tick_landing(monkeypatch, reverse):
    world = ArenaRound(17)
    support, falling = [x for x in world.items.values() if x.mode == 'sorting'][:2]
    try:
        for item in (support, falling):
            item.variant = 'orange'
            item.target = support.target
            item.attempts = 1
        support.landed = True
        support.held = 17
        world.data.xpos[support.body, 2] = workcell.TABLE_HEIGHT + .2
        falling.in_flight = True
        falling.air = 100
        falling.lateral_rotation = .3
        neighbors = {support.id: set(world.arms[support.arm]['pads']), falling.id: set(support.geoms)}
        monkeypatch.setattr(world, 'contacts', lambda item: neighbors.get(item.id, set()))
        if reverse:
            world.items = dict(reversed(list(world.items.items())))
        world.track_items()
        assert not support.landed and not falling.landed
    finally:
        world.close()
