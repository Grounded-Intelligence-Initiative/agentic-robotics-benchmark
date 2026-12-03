#!/usr/bin/env bash
# Detached job wrapper on a droplet: job.sh <name> <cmd...>
name=$1; shift
mkdir -p ~/inhand-runs/"$name"
cd ~/inhand-runs/"$name"
touch running
"$@" > out.jsonl 2> err.txt
rm -f running
