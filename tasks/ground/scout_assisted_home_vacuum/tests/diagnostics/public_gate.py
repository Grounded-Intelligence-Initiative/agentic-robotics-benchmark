"""Run the public positive through native ALE, separately from the random-home oracle gate."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess


PLAYER = """#!/usr/bin/env python3
import json, sys
from pathlib import Path
tape=[json.loads(line) for line in Path(__file__).with_name("tape.jsonl").read_text().splitlines()]
print("READY",flush=True)
for line in sys.stdin:
    m=json.loads(line)
    if m["type"]=="act":
        a=tape[m["t"]] if m["t"]<len(tape) else {"vacuum":[0,0,False],"drone":[0,0,0,0]}
        print(json.dumps({"action":a}),flush=True)
    else: print('{"ok":true}',flush=True)
    if m["type"]=="close": break
"""


def main(ale, out):
    source = Path(__file__).resolve().parents[2]
    out = out.resolve()
    out.mkdir(exist_ok=False, parents=True)
    task = out / source.name
    shutil.copytree(
        source,
        task,
        ignore=shutil.ignore_patterns(
            "solution", "diagnostics", "__pycache__", ".ale-cache"
        ),
    )
    # This fixture changes only the source of home draws in an external copy.
    # Production verify.py has no seed/replay switches. Keep its scoring code intact.
    tests = task / "tests"
    (tests / "verify.py").rename(tests / "production_verify.py")
    (tests / "verify.py").write_text(
        "import production_verify as v\nv.evaluation_homes=lambda rng,count:[(617,None)]*count\nv.main()\n"
    )
    cfg = json.loads((tests / "grader_config.json").read_text())
    cfg["episodes"] = 1
    (tests / "grader_config.json").write_text(json.dumps(cfg))
    solution = task / "solution"
    solution.mkdir()
    shutil.copyfile(
        source / "tests/diagnostics/onboard/success-617.jsonl", solution / "tape.jsonl"
    )
    (solution / "player.py").write_text(PLAYER)
    script = solution / "solve.sh"
    script.write_text(
        "#!/bin/sh\nset -eu\n"
        'src="$(cd "$(dirname "$0")" && pwd)"\ncd /home/user/submission\n'
        'install -m644 "$src/player.py" player.py\n'
        'install -m644 "$src/tape.jsonl" tape.jsonl\n'
        "printf '%s\\n' '#!/bin/sh' 'exec /opt/venv/bin/python3 -u /home/user/submission/player.py' > run.sh\n"
        "chmod +x run.sh\n"
    )
    script.chmod(0o755)
    subprocess.run(
        [
            str(ale.resolve()),
            "run",
            str(task),
            "--agent",
            "oracle",
            "--episodes",
            "1",
            "--concurrency",
            "1",
            "--episode-retries",
            "0",
            "--no-resume",
            "--runs-dir",
            str(out / "runs"),
            "--run-id",
            "public-golden",
            "--set",
            'container.provider="docker"',
        ],
        check=True,
        env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
    )
    (report,) = (out / "runs/public-golden").glob("*/verification.json")
    verdict = json.loads(report.read_text())
    metrics = verdict["metrics"]
    if (
        metrics.get("episodes") != 1
        or metrics.get("episodes_aborted") != 0
        or metrics.get("full_mission_rate") != 1
    ):
        raise RuntimeError(f"Public physical replay did not pass: {metrics}")
    print(
        json.dumps(
            {
                "scope": "one fixed public home, not hidden acceptance",
                "measured": metrics,
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--ale", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    main(args.ale, args.out)
