#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
sub=${ALE_HOME:-/home/user}/submission
mkdir -p "$sub"
install -m 644 "$here/controller.py" "$sub/controller.py"
install -m 755 "$here/run.sh" "$sub/run.sh"
