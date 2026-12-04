#!/usr/bin/env bash
# Setup — the engine uploads all of environment/setup/ to /opt/ale/setup once the sandbox
# is up and runs `bash setup.sh` there as trusted root (cwd = that folder, network open),
# before the agent phase, within a fixed 1800 s. This folder is not part of the image's
# build context.
#
# Two jobs: put the agent-visible material (payload/) into the agent home, and record the
# commissioning sessions the agent gets (logs/) on the real cell. The recorder, the
# simulator and the real cell's parameters (gen/) are deleted before the agent starts.
# Uploads ignore the modes in git (files arrive as 0644, folders as 0755), so staged
# scripts are invoked through their interpreter.
set -euo pipefail
umask 022
export HOME=/root PYTHONNOUSERSITE=1
unset PYTHONPATH PYTHONSTARTUP

HOME_DIR="${ALE_HOME:-/home/user}"
AGENT_USER="$(basename "$HOME_DIR")"

# cp -r, NOT -a: with -a the `payload/.` form also copies the payload directory's own
# root ownership onto the agent home, locking the agent out of its own workspace.
cp -r payload/. "$HOME_DIR/"
for entry in payload/* payload/.[!.]*; do
  [ -e "$entry" ] || continue
  chown -R "$AGENT_USER:$AGENT_USER" "$HOME_DIR/$(basename "$entry")"
done
mkdir -p "$HOME_DIR/submission" && chown "$AGENT_USER:$AGENT_USER" "$HOME_DIR/submission"

# The session's time stamp (session_time.sh in the agent's home reads it): written now, a
# few minutes before the agent's session starts, in a folder that is root's, so that the
# agent's account can read it and cannot change or replace it (a root-owned file in the
# agent's own home could be renamed away and written anew).
install -d -o root -g root -m 755 /run/session
date -u +%s > /run/session/start
chown root:root /run/session/start && chmod 0444 /run/session/start

chmod 700 gen
/opt/venv/bin/python3 gen/gen_logs.py "$HOME_DIR/logs" "$HOME_DIR/plans/practice_plans.json" \
  "$HOME_DIR/docs/cell.json"
chown -R "$AGENT_USER:$AGENT_USER" "$HOME_DIR/logs"
rm -rf gen
find / -xdev -name '__pycache__' -path '*gen*' -prune -exec rm -rf {} + 2>/dev/null || true
