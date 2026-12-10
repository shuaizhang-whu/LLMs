#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/../common.sh" 45
until compgen -G 'local_repro/results/stock_repeat/45/tau2_*/summary.json' >/dev/null && compgen -G 'local_repro/results/stock_repeat/67/tau2_*/summary.json' >/dev/null; do sleep 12; done
"$client_python" local_repro/audit.py report stock_repeat | tee local_repro/stock_repeat/report.log
"$client_python" local_repro/combined_results.py stock | tee local_repro/stock_repeat/combined.log
