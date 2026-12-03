#!/usr/bin/env bash
# Manage the arb-inhand droplet fleet. Reads droplet IPs from
# runs/inhand/fleet/droplets.json at the repo root.
set -e
ROOT=$(cd "$(dirname "$0")/../../../../../../" && pwd)
T=tasks/hand/tactile_inhand_reorientation_unknown_mass
JSON=$ROOT/runs/inhand/fleet/droplets.json
KEY=${ARB_SSH_KEY:-$HOME/.ssh/arb_screen_ed25519}
SSH="ssh -i $KEY -o ConnectTimeout=10"

ips() { python3 -c "import json;[print(d['ip']) for d in json.load(open('$JSON'))]"; }
name_of() { python3 -c "import json;[print(d['name']) for d in json.load(open('$JSON')) if d['ip']=='$1']"; }

cmd=${1:-help}; shift || true
case "$cmd" in
  sync)
    for ip in $(ips); do
      rsync -az --delete -e "ssh -i $KEY" \
        "$ROOT/$T/" "arb@$ip:arb/$T/" &
    done; wait; echo synced;;
  run)
    # fleet.sh run <name> <droplet-name|ip> <cmd...>
    name=$1; drop=$2; shift 2
    ip=$drop
    echo "$drop" | grep -q '\.' || ip=$(python3 -c "import json;print([d['ip'] for d in json.load(open('$JSON')) if d['name']=='$drop'][0])")
    $SSH arb@$ip "mkdir -p inhand-runs/$name && nohup bash -c '$*' > inhand-runs/$name/log.txt 2>&1 & echo started:$!";;
  status)
    for ip in $(ips); do
      echo "== $(name_of $ip) $ip"
      $SSH arb@$ip 'cat ~/inhand-runs/status.json 2>/dev/null || echo no-status'
    done;;
  collect)
    for ip in $(ips); do
      n=$(name_of $ip)
      mkdir -p "$ROOT/runs/inhand/fleet/$n"
      rsync -az -e "ssh -i $KEY" "arb@$ip:inhand-runs/" "$ROOT/runs/inhand/fleet/$n/"
    done; echo collected;;
  *) echo "usage: fleet.sh {sync|run <name> <droplet> <cmd>|status|collect}";;
esac
