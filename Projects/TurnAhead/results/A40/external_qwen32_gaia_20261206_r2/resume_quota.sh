set -euo pipefail
umask 077
cd "$(dirname "$0")"
export https_proxy=http://127.0.0.1:17897 http_proxy=http://127.0.0.1:17897 HTTP_PROXY=http://127.0.0.1:17897 HTTPS_PROXY=http://127.0.0.1:17897
if [[ "$1" == 45 ]]; then
    bash queue_quota.sh bfcl
    bash release.sh gaia-origin
else
    bash run_quota_arm.sh methods --run >>methods.eval.log 2>&1
    python -c 'import json;assert json.load(open("methods/summary.json"))["complete"]'
    bash release.sh hotpotqa-ngram
fi
