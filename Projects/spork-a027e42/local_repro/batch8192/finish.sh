#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/../common.sh" 45
until compgen -G 'local_repro/results/batch8192/45/tau2_*/summary.json' >/dev/null && compgen -G 'local_repro/results/batch8192/67/tau2_*/summary.json' >/dev/null; do sleep 12; done
"$client_python" local_repro/audit.py report batch8192 | tee local_repro/batch8192/report.log
"$client_python" local_repro/batch8192/report.py | tee local_repro/batch8192/matched.log
