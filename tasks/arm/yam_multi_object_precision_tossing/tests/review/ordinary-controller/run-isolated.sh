#!/bin/bash
set -euo pipefail
mkdir -p /opt/ale/tests /home/user/submission /logs/verifier
cp -a /root/tests-source/. /opt/ale/tests/
chmod 700 /opt/ale /logs/verifier
cp -a /artifact/. /home/user/submission/
chown -R user:user /home/user/submission
export PYTHONPATH=/opt/station:/opt/ale/tests
export MUJOCO_GL=egl
exec /opt/physics/bin/python /root/audit/check_isolated.py --output /root/audit-result
