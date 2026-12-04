#!/usr/bin/env bash
# The task's reference solution, run in place of the agent by `ale validate` — the engine
# uploads solution/ to ~/.ale-solution and runs `bash solve.sh` there (cwd = that folder)
# as the same unprivileged account, under the same [agent] timeout and network. It
# installs the reference guardrail as the submission. guardsim.py is used for its
# kinematics and camera-projection helpers on the NOMINAL arm only; everything in it
# that the reference uses is stated in docs/spec.md. The controller law, the two braking
# limits and the image age (3 periods) are constants in guard.py: they are what the
# recorded sessions show.
set -euo pipefail

HOME_DIR="${ALE_HOME:-/home/user}"
SUB="$HOME_DIR/submission"
HERE="$(cd "$(dirname "$0")" && pwd)"
mkdir -p "$SUB"
cp "$HERE/guard.py" "$HERE/guardsim.py" "$SUB/"
cp "$HOME_DIR/docs/cell.json" "$SUB/cell.json"
cat > "$SUB/run.sh" <<'RUN'
#!/usr/bin/env bash
exec /opt/venv/bin/python3 guard.py
RUN
chmod +x "$SUB/run.sh"
echo "[oracle] submission ready at $SUB" >&2
