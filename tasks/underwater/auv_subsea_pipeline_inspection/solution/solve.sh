#!/bin/sh
set -eu
dest="${ALE_HOME:-/home/user}/submission"
mkdir -p "$dest"
install -m 644 "$(dirname "$0")/controller.py" "$dest/controller.py"
install -m 755 "$(dirname "$0")/run.sh" "$dest/run.sh"
