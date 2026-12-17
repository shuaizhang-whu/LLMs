#!/usr/bin/env bash
set -euo pipefail
lane=$1
phase=$2
shift 2
work=$(cd "$(dirname "$0")" && pwd)
source "$work/../common.sh" 67
case "$lane" in 01) port=8061;; 67) port=8067;; *) exit 2;; esac
export CUDA_VISIBLE_DEVICES=''
mkdir -p "$work/logs"
exec >>"$work/logs/$phase-$lane.log" 2>&1
echo "$(date -Is) $phase/$lane schedule: $*"
while ! curl -sf --max-time 3 "http://127.0.0.1:$port/health" >/dev/null; do
    kill -0 "$(cat "$work/server-$lane.pid")"
    sleep 15
done
if [[ "$phase" == smoke ]]; then
    "$client_python" local_repro/audit.py service "$port" "$work/services/$lane"
    test -s "$work/verification.json"
fi
for arm in "$@"; do
    echo "$(date -Is) $phase/$lane/$arm starting"
    "$client_python" -u "$work/run_arm.py" "$phase" "$lane" "$arm" "$port"
done
echo "$(date -Is) $phase/$lane completed"
