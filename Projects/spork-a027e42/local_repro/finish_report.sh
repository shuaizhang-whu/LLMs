#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/common.sh" 45
until compgen -G 'local_repro/results/formal/45/tau2_*/summary.json' >/dev/null && compgen -G 'local_repro/results/formal/67/tau2_*/summary.json' >/dev/null; do
    sleep 20
done
"$client_python" -u local_repro/audit.py report | tee local_repro/logs/report.log
"$client_python" -u local_repro/compare_previous.py | tee local_repro/logs/comparison-previous.log
