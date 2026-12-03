#!/usr/bin/env bash
set -euo pipefail
umask 022
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
unset PYTHONPATH PYTHONSTARTUP
here=$(cd "$(dirname "$0")" && pwd)
trap 'rm -rf "$here/gen"' EXIT
home=${ALE_HOME:-/home/user}
mkdir -p "$home"/{practice_logs,submission}
cp -R "$here/payload/." "$home/"
chmod 700 "$here/gen"
python3 -B "$here/gen/gen_logs.py" "$home"
if [[ $(id -u) == 0 ]]; then
    chown -R user:user "$home"/{docs,tools,examples,submission,practice_logs}
fi
