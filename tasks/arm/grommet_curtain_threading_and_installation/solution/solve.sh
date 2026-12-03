#!/usr/bin/env bash
set -euo pipefail

solution="$(cd -- "$(dirname -- "$0")" && pwd)"
submission="${ALE_HOME:-/home/user}/submission"
install -d "$submission"
install -m 0644 "$solution/mujoco_expert.py" "$submission/mujoco_expert.py"
install -m 0644 "$solution/mujoco_manipulation.py" "$solution/curtain_motion.npz" "$solution/fixed_layout_motion.npz" "$submission/"
install -m 0600 "$solution/oracle_token" "$submission/.oracle_token"
cat > "$submission/run.sh" <<'SH'
#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
exec python3 -B mujoco_expert.py
SH
