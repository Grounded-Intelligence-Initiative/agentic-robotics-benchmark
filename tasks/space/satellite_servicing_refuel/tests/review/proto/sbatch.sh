#!/bin/bash
cd "$(dirname "$0")"; PY=/home/zwqty/ale-robotics-contrib/.venv-cnc/bin/python
for nz in 0 0.0005; do $PY sensor_cap.py 20 $nz > out/sensor_$nz.jsonl 2>&1; done
