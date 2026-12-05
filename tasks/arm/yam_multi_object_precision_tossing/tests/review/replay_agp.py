"""Maintainer audit of frozen RGB-D-developed actions on the studied layout."""
import json
from pathlib import Path

from workcell import ArenaRound


def main():
    fixture = Path(__file__).with_name('fixtures') / 'agp-selected-layout-successes.json'
    cases = json.loads(fixture.read_text())
    for case in cases:
        assert len(case['actions']) <= 20
        world = ArenaRound(17)
        try:
            world.observation()
            for action in case['actions']:
                world.step(action)
                world.observation()
            rewards = {item['id']: item['scored'] for item in world.result()['items']}
            assert rewards[case['target']], (case['session'], case['trial'], rewards)
            print(f"{case['target']}: success ({len(case['actions'])} actions)", flush=True)
        finally:
            world.close()
    print(f'{len(cases)} independently reset cases passed', flush=True)


if __name__ == '__main__':
    main()
