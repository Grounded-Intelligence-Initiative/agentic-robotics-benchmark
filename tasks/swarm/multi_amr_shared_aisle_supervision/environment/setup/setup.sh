#!/usr/bin/env bash
# Setup stage: copies payload/ into /home/user/, generates the six 45 s practice
# sessions in /home/user/logs/, removes gen/, and records session start time.
set -euo pipefail
umask 022
export HOME=/root PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
unset PYTHONPATH PYTHONSTARTUP

HERE="$(cd "$(dirname "$0")" && pwd)"
HOME_DIR="${ALE_HOME:-/home/user}"
AGENT_USER="$(basename "$HOME_DIR")"

cp -r "$HERE/payload/." "$HOME_DIR/"
for entry in "$HERE"/payload/* "$HERE"/payload/.[!.]*; do
  [ -e "$entry" ] || continue
  chown -R "$AGENT_USER:$AGENT_USER" "$HOME_DIR/$(basename "$entry")"
done
mkdir -p "$HOME_DIR/submission" "$HOME_DIR/logs"
chown "$AGENT_USER:$AGENT_USER" "$HOME_DIR/submission" "$HOME_DIR/logs"
chmod +x "$HOME_DIR/examples/passthrough/run.sh"

# Generate the six practice sessions, then delete gen/ before starting the agent clock.
chmod 700 "$HERE/gen"
/opt/venv/bin/python3 -B "$HERE/gen/gen_logs.py" "$HOME_DIR/logs"
chown -R "$AGENT_USER:$AGENT_USER" "$HOME_DIR/logs"
rm -rf "$HERE/gen"
find "$HERE" -name '__pycache__' -prune -exec rm -rf {} + 2>/dev/null || true

install -d -o root -g root -m 755 /run/session
date -u +%s > /run/session/start
chown root:root /run/session/start && chmod 0444 /run/session/start

cat > "$HOME_DIR/session_time.sh" <<'EOF'
#!/usr/bin/env bash
start=$(cat /run/session/start 2>/dev/null || date -u +%s)
now=$(date -u +%s)
used=$(( (now - start) / 60 ))
left=$(( 90 - used ))
echo "Session time: ${used} min used, ~${left} min left (90 min hard limit)"
EOF
chmod +x "$HOME_DIR/session_time.sh"
chown "$AGENT_USER:$AGENT_USER" "$HOME_DIR/session_time.sh"
