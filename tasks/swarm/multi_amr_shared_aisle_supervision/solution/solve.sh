#!/usr/bin/env bash
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
SUB="/home/user/submission"
mkdir -p "$SUB"
cp "$HERE/supervisor.py" "$SUB/supervisor.py"
cat > "$SUB/run.sh" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
exec /opt/venv/bin/python3 -u "$(dirname "$0")/supervisor.py"
EOF
chmod +x "$SUB/run.sh"
