#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/../common.sh" 45
until compgen -G 'local_repro/results/stock/45/tau2_*/summary.json' >/dev/null && compgen -G 'local_repro/results/stock/67/tau2_*/summary.json' >/dev/null; do sleep 12; done
"$client_python" local_repro/audit.py report stock | tee local_repro/stock/report.log
