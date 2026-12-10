#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/../common.sh" 45
until compgen -G 'local_repro/results/reverse/45/tau2_*/summary.json' >/dev/null && compgen -G 'local_repro/results/reverse/67/tau2_*/summary.json' >/dev/null; do sleep 12; done
"$client_python" local_repro/audit.py report reverse | tee local_repro/reverse/report.log
"$client_python" local_repro/combined_results.py | tee local_repro/reverse/combined.log
