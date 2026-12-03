"""Run a submission on the evaluation layout through the controller interface."""

import json
from pathlib import Path
import subprocess
import sys

from mujoco_scene import CurtainScene, encode_observation


def run(submission, steps):
    env = CurtainScene(robot=True)
    with env.rgbd_cameras() as capture, subprocess.Popen(
        ["bash", "run.sh"], cwd=submission, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
    ) as child:
        def request(message):
            print(json.dumps(message), file=child.stdin, flush=True)
            return json.loads(child.stdout.readline())

        if child.stdout.readline().strip() != "READY":
            raise ValueError("run.sh must print READY on startup")
        try:
            request({"type": "reset"})
            for t in range(steps):
                reply = request({"type": "act", "t": t, "obs": encode_observation(capture())})
                if reply.get("done") is True:
                    break
                env.apply_action(reply["action"])
            request({"type": "close"})
            result = env.measure()
            print(json.dumps({key: result[key] for key in (
                "correct_eyelets", "eyelets_between_hooks", "rod_on_both_brackets", "installed",
            )}), flush=True)
        finally:
            if child.poll() is None:
                child.terminate()


def main():
    if len(sys.argv) not in (2, 3):
        raise SystemExit("Usage: python3 /opt/curtain/practice.py SUBMISSION [STEPS]")
    submission = Path(sys.argv[1]).resolve()
    steps = int(sys.argv[2]) if len(sys.argv) == 3 else 120
    if steps < 1:
        raise ValueError("STEPS must be positive")
    run(submission, steps)


if __name__ == "__main__":
    main()
