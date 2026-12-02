#!/bin/bash
# checkpoint B batches, one safe-run scope; benchb.py uses a 4-worker pool, modes run one after another
cd "$(dirname "$0")"; PY=/home/zwqty/ale-robotics-contrib/.venv-cnc/bin/python
OUT=${OUT:-outb}; mkdir -p $OUT
for mode in "$@"; do $PY benchb.py $mode 20 > $OUT/${mode/:/_}.jsonl 2>&1; done
