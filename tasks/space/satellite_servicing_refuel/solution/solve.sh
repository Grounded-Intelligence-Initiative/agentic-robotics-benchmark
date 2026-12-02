#!/usr/bin/env bash
# Privileged reference solution: a scripted controller (oracle.py) that reads the token truth (the simulation's state
# and the client's hidden values: its mass properties and tumble, the ring's load limits, the flap's peel and tear,
# each cap's form, breakaway, yield and limits) and drives the servicer, its arm and its tools with the same actions
# an agent sends, over the grading wire (oracle_main.py). tests/verify.py adds `truth` to every observation only when
# the submission's .oracle_token hashes to tests/hidden/oracle_token.sha256. It predicts the tumble to pick the
# window when the ring faces the servicer, flies to a station, tracks the ring and closes on it, detumbles the
# stack with a soft arm and the thrusters, berths, peels the flap below its tear force, removes each cap with the
# technique its form needs below its yield, fills, and re-caps both to their stated torque. Runs as the agent
# account; reads nothing outside solution/.
set -euo pipefail
SUB="${ALE_HOME:-/home/user}/submission"
HERE="$(cd "$(dirname "$0")" && pwd)"
mkdir -p "$SUB"
cp -r "$HERE"/oracle/. "$SUB/"
cp "$HERE/oracle_token" "$SUB/.oracle_token"
cat > "$SUB/run.sh" <<'SH'
#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
exec /opt/venv/bin/python3 -I oracle_main.py
SH
chmod +x "$SUB/run.sh"
echo "[oracle] submission ready at $SUB" >&2
