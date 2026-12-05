#!/bin/sh
set -eu
cd "$(dirname "$0")"
exec "${ALE_VERIFY_PYTHON:-python3}" -B verify.py
