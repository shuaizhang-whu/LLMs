#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/../common.sh" 45
until grep -q 'd1_d2 ::' local_repro/stock_repeat/formal-45.log 2>/dev/null && grep -q 'baseline ::' local_repro/stock_repeat/formal-67.log 2>/dev/null; do sleep 2; done
exec "$client_python" -u local_repro/audit.py monitor stock_repeat
