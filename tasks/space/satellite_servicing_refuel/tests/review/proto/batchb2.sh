#!/bin/bash
# checkpoint B hardening batches in one safe-run scope; each python call uses a 4-worker pool, calls run in sequence
cd "$(dirname "$0")"; PY=/home/zwqty/ale-robotics-contrib/.venv-cnc/bin/python; mkdir -p outb
for mode in ref naive ablate:grapple ablate:capture ablate:peel ablate:cap; do $PY benchb.py $mode 20 > outb/${mode/:/_}.jsonl 2>&1; done
for g in g0 g1; do $PY genericb.py $g 20 > outb/generic_$g.jsonl 2>&1; done
$PY genericb.py g0 20 0.0005 > outb/generic_g0_noise.jsonl 2>&1
