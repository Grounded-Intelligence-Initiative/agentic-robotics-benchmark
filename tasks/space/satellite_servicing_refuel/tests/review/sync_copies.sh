#!/usr/bin/env bash
# Maintainers: copy the grader's model files to their byte copies (the commissioning service, the reference) and
# check them. Run from the task folder: bash tests/review/sync_copies.sh
set -euo pipefail
for f in sat_sim.py sat_env.py episode.py mli.png; do cp tests/$f environment/commission_service/$f; done
for f in sat_sim.py mli.png; do cp tests/$f solution/oracle/$f; done
for f in sat_sim.py sat_env.py episode.py mli.png; do cmp tests/$f environment/commission_service/$f; done
for f in sat_sim.py mli.png; do cmp tests/$f solution/oracle/$f; done
echo "copies in sync"
