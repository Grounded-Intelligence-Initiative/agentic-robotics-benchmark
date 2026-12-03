#!/usr/bin/env bash
# Gate 3 shortcut ladder: score every submission in submissions/ plus S5
# (the token-carrying oracle, a diagnostic upper rung, not a valid
# submission) with one full grader verify each. Runs on a droplet with the
# repo at ~/arb (commit 05c6fe33) and image arb-inhand-task:0.2.
# Results land in ~/inhand-runs/gate3/<rung>/verdict.json.
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
OUT=~/inhand-runs/gate3
mkdir -p "$OUT"
# S5: build the oracle submission exactly like solution/solve.sh does.
S5="$HERE/submissions/s5"
rm -rf "$S5"
TASK=~/arb/tasks/hand/tactile_inhand_reorientation_unknown_mass
mkdir -p "$S5"
cp -r "$TASK/solution/oracle/." "$S5/"
cp -r "$TASK/solution/leap_hand" "$S5/leap_hand"
mv "$S5/oracle_token" "$S5/.oracle_token"
cat > "$S5/run.sh" <<'SH'
#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export INHAND_LEAP_DIR="$(cd "$(dirname "$0")" && pwd)/leap_hand"
exec /opt/venv/bin/python3 -I oracle_main.py
SH
chmod +x "$S5/run.sh"
for rung in s0 s1 s2 s3 s4 s5; do
  if [ -f "$OUT/$rung/verdict.json" ]; then
    echo "$rung already done"
    continue
  fi
  echo "=== $rung $(date -u +%T) ==="
  bash "$HERE/run_verify.sh" "$HERE/submissions/$rung" "$OUT/$rung"
done
echo "ladder done $(date -u +%T)"
