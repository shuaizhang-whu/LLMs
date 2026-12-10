#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
until grep -q 'baseline ::' local_repro/logs/formal-45.log 2>/dev/null && grep -q 'baseline ::' local_repro/logs/formal-67.log 2>/dev/null; do sleep 2; done
exec /data/zhangs/anaconda3/envs/spork/bin/python -u local_repro/audit.py monitor
