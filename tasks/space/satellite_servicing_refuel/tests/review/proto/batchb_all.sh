#!/bin/bash
# checkpoint B final batches, ONE safe-run scope; every python call uses at most 4 workers; calls run in sequence
cd "$(dirname "$0")"; PY=/home/zwqty/ale-robotics-contrib/.venv-cnc/bin/python; mkdir -p outb
MUJOCO_GL=egl $PY camref.py 20 > outb/camref.jsonl 2> outb/camref.err
./batchb2.sh
