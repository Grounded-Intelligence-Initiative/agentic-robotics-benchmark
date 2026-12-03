#!/usr/bin/env bash
# Privileged reference solution: a predictive-sampling MPC that reads the
# cell's ground-truth state (_gt in each observation). The grader attaches
# _gt only for a submission carrying solution/oracle/oracle_token, whose
# SHA-256 alone is staged with the grader (tests/hidden/oracle_token.sha256).
# Runs as the agent account; reads nothing outside the submission copy.
set -euo pipefail
SUB="${ALE_HOME:-/home/user}/submission"
HERE="$(cd "$(dirname "$0")" && pwd)"
mkdir -p "$SUB"
cp -r "$HERE/oracle/." "$SUB/"
cp -r "$HERE/leap_hand" "$SUB/leap_hand"
mv "$SUB/oracle_token" "$SUB/.oracle_token"
cat > "$SUB/run.sh" <<'SH'
#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export INHAND_LEAP_DIR="$(cd "$(dirname "$0")" && pwd)/leap_hand"
exec /opt/venv/bin/python3 -I oracle_main.py
SH
chmod +x "$SUB/run.sh"
echo "[oracle] submission ready at $SUB" >&2
