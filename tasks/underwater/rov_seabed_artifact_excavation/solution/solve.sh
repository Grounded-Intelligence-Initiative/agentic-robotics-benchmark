#!/usr/bin/env bash
# Privileged reference solution: a scripted controller (oracle.py) that reads the token truth (the vehicle's and the
# grid frame's poses, the current, every find's pose, state and limits, the silt round each find) and drives the
# vehicle and both arms with the same low-level actions an agent sends, over the grading wire (oracle_main.py).
# tests/verify.py adds `truth` to every observation only when the submission's .oracle_token hashes to
# tests/hidden/oracle_token.sha256. Per find: the vehicle seats its clamp on the rail nearest the find; the dredge
# digs concentric loops round the find's outline (mouth at least 6 cm from it) until it is exposed and its breakout
# force has fallen below half its lift limit and half what the jaws can hold; the grab arm takes it across its axis,
# away from its flaw, with 70 % of its grip limit, pulls it free in 2 mm steps, lifts it over the rail and puts it
# down in its slot in the basket. The vehicle unclamps and moves when the next find is nearer another rail. Runs as
# the agent account; reads nothing outside solution/.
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
