"""Write tests/scenes/hidden.json: the grader's hidden draws (salt from
tests/grader_config.json) cached, so verify.py does not re-run the scene
generator's ground-truth feasibility episodes.

    python gen_hidden.py <i>          # one draw -> hidden_<i>.json (parallel)
    (make_quotas.py measures each draw's quota and merges both into scenes/hidden.json)
"""

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
TASK = os.path.dirname(HERE)
sys.path.insert(0, TASK)
import verify  # noqa: E402


def main():
    cfg = json.load(open(os.path.join(TASK, "grader_config.json")))
    salt = cfg["scene_salt"]
    i = int(sys.argv[1])
    scene = verify._draw_scene_fresh(salt, i)
    with open(os.path.join(HERE, "hidden_{}.json".format(i)), "w") as fh:
        json.dump(scene, fh)
    print(i, scene["_family"])


if __name__ == "__main__":
    main()
