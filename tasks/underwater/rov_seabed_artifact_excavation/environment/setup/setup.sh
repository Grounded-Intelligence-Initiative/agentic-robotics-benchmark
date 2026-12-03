#!/usr/bin/env bash
# Setup (trusted root, before the agent's session, cwd /opt/ale/setup): stage the givens into the agent home (the
# manual, the arm kinematics, the commissioning client, the wire skeleton, the session-time script), write the
# session's time stamp, and start the commissioning service under its own account. Nothing hidden is in this folder.
set -euo pipefail
umask 022
export HOME=/root PYTHONNOUSERSITE=1
unset PYTHONPATH PYTHONSTARTUP
HOME_DIR="${ALE_HOME:-/home/user}"
AGENT_USER="$(basename "$HOME_DIR")"
# cp -r, NOT -a: with -a the `payload/.` form also copies the payload directory's own root ownership onto the agent
# home, which would shut the agent out of its own workspace.
cp -r payload/. "$HOME_DIR/"
for entry in payload/* payload/.[!.]*; do
  [ -e "$entry" ] || continue
  chown -R "$AGENT_USER:$AGENT_USER" "$HOME_DIR/$(basename "$entry")"
done
mkdir -p "$HOME_DIR/submission" && chown "$AGENT_USER:$AGENT_USER" "$HOME_DIR/submission"

install -d -o root -g root -m 755 /run/session
date -u +%s > /run/session/start
chown root:root /run/session/start && chmod 0444 /run/session/start

SERVICE=/opt/rovsite-commission
[ -f "$SERVICE/commissiond.py" ] || { echo "[setup] the image lacks the commissioning service ($SERVICE)" >&2; exit 1; }
install -d -o rovsite -g rovsite -m 755 /run/rovsite
rm -f /run/rovsite/commission.sock
setsid runuser -u rovsite -- env HOME="$SERVICE" MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    OPENBLAS_CORETYPE=Haswell OPENBLAS_L2_SIZE=256 NPY_DISABLE_CPU_FEATURES="X86_V4 AVX512_ICL AVX512_SPR" OPENCV_IPP=avx2 \
    /bin/bash -c 'cd /opt/rovsite-commission/state; exec >> /opt/rovsite-commission/state/commissiond.out 2>&1; while :; do /opt/venv/bin/python3 -B -s /opt/rovsite-commission/commissiond.py; sleep 2; done' \
    < /dev/null > /dev/null 2>&1 &
for _ in $(seq 1 120); do [ -S /run/rovsite/commission.sock ] && break; sleep 0.5; done
[ -S /run/rovsite/commission.sock ] || { echo "[setup] the commissioning service did not come up" >&2; exit 1; }
echo "[setup] givens staged in $HOME_DIR; commissioning service on /run/rovsite/commission.sock" >&2
