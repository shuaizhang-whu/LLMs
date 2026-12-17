#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
case "$1" in
    01) smoke=(serial ref read stream both); pilot=(ref read stream both);;
    67) smoke=(both stream read ref serial); pilot=(both stream read ref);;
    *) exit 2;;
esac
bash lane.sh "$1" smoke "${smoke[@]}"
bash lane.sh "$1" pilot "${pilot[@]}"
