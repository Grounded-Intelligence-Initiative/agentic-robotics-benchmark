#!/usr/bin/env bash
# Gate 3 verify runner: score one submission with the real grader (tests/test.sh
# -> verify.py) the way the engine's verify stage does -- as root, in a fresh
# container of the task image, tests/ staged root-only, the submission restored
# at /home/user/submission.
#
# Usage (on a droplet with the repo at ~/arb and image arb-inhand-task:0.2):
#   run_verify.sh <submission_dir> <out_dir>
# Writes <out_dir>/verdict.json (the kit envelope), grader.log, grader.stderr.
set -euo pipefail
SUB="$(cd "$1" && pwd)"
OUT="$(mkdir -p "$2" && cd "$2" && pwd)"
TASK=~/arb/tasks/hand/tactile_inhand_reorientation_unknown_mass
STAGE=$(mktemp -d /tmp/gate3-stage-XXXX)
cp -a "$TASK/tests/." "$STAGE/"
find "$STAGE" -name __pycache__ -type d -exec rm -rf {} + 2>/dev/null || true
chmod -R go-rwx "$STAGE"
mkdir -p "$OUT/logs-verifier"
docker run --rm \
  -e ROBOTICS_GRADER_VERDICT_PATH=/logs/out/verdict.json \
  -v "$STAGE":/opt/ale/tests \
  -v "$SUB":/opt/ale/artifact:ro \
  -v "$OUT/logs-verifier":/logs/out \
  arb-inhand-task:0.2 \
  bash -c 'rm -rf /home/user/submission \
    && cp -a /opt/ale/artifact /home/user/submission \
    && cd /opt/ale/tests && bash test.sh' \
  > "$OUT/grader.log" 2> "$OUT/grader.stderr" || true
rm -rf "$STAGE" 2>/dev/null || sudo rm -rf "$STAGE"
echo "== verdict =="
cat "$OUT/logs-verifier/verdict.json" 2>/dev/null || echo "NO VERDICT"
