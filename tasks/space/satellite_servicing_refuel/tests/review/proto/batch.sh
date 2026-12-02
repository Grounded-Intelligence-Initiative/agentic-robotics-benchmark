#!/bin/bash
# one safe-run scope: reference, naive, then single-step ablations; bench.py uses a 4-worker pool, runs are sequential
cd "$(dirname "$0")"
PY=/home/zwqty/ale-robotics-contrib/.venv-cnc/bin/python
OUT=${OUT:-out}
mkdir -p $OUT
for mode in "$@"; do $PY bench.py $mode 20 > $OUT/${mode/:/_}.jsonl 2>&1; done
