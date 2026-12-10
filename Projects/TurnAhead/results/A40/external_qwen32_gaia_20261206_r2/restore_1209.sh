set -eu
cd "$(dirname "$0")"
umask 077
case "$1" in
origin) port=8033; cards=4,5; cmd="bash $PWD/serve_origin.sh";;
methods) port=8034; cards=6,7; cmd="bash $PWD/../external_qwen32_serial_ngram_20261206/launch.sh hotpotqa serve";;
esac
if [[ $2 == service ]]; then
 until nvidia-smi -i "$cards" --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1>2048{bad=1} END{exit NR!=2 || bad}'; do sleep 30; done
 exec $cmd
fi
until curl --noproxy '*' -fsS --max-time 3 "http://127.0.0.1:$port/health" >/dev/null 2>&1; do sleep 10; done
export http_proxy=http://127.0.0.1:17897 https_proxy=http://127.0.0.1:17897 HTTPS_PROXY=http://127.0.0.1:17897 HTTP_PROXY=http://127.0.0.1:17897
bash run_quota_arm.sh "$1" --run >> "$1.eval.log" 2>&1
python -c 'import json,sys;assert json.load(open(sys.argv[1]+"/summary.json"))["complete"]' "$1"
tmux send-keys -t "vllm:gaia-$1" C-c
