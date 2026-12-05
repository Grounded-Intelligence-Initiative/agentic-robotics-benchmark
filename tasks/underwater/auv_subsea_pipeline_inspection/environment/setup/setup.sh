#!/bin/sh
set -eu
umask 022
here=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
trap 'rm -rf "$here/gen"' EXIT
home=${ALE_HOME:-/home/user}
mkdir -p "$home/submission" "$home/practice_logs"
cp -R "$here/payload/." "$home/"
chmod 755 "$home/examples/passthrough/run.sh"
chmod 700 "$here/gen"
python3 -IB "$here/gen/gen_logs.py" "$home"
if [ "$(id -u)" = 0 ]; then
    chown -R user:user "$home/docs" "$home/examples" "$home/tools" "$home/practice_logs" "$home/submission"
fi
