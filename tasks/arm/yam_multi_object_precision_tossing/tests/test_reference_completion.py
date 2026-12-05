"""Public-layout reference performance under the current physical model."""
import json
from pathlib import Path
import sys

SOLUTION = Path(__file__).resolve().parents[1] / "solution"
sys.path.insert(0, str(SOLUTION))
from agent import Reference
from reference import reference_observation
from workcell import ArenaRound, MAX_ACTIONS


def test_public_reference_completes_all_thirteen_items():
    world = ArenaRound(17)
    controller = Reference(json.loads((SOLUTION / "fixed_motions.json").read_text()))
    try:
        for turn in range(MAX_ACTIONS):
            action = controller.act(turn, reference_observation(world))
            if action == {"finish": True}:
                break
            world.step(action)
        result = world.result()
        missed = [item["id"] for item in result["items"] if not item["scored"]]
        assert not missed, missed
        assert (result["left"], result["right"]) == (6, 7)
    finally:
        controller.kinematics.close()
        world.close()
