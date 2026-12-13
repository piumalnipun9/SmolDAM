#!/usr/bin/env bash
# Wait until no process of USER is on GPU index GPU, then run the given command (with CUDA_VISIBLE_DEVICES=GPU).
# Usage: scripts/run_when_gpu_free.sh <gpu> <user> <command...>
GPU=$1; WHO=$2; shift 2
UUID=$(nvidia-smi --query-gpu=index,uuid --format=csv,noheader | awk -F', ' -v g="$GPU" '$1==g{print $2}')
echo "$(date) waiting for $WHO to leave GPU $GPU ($UUID)"
while true; do
  busy=0
  for p in $(nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader | awk -F', ' -v u="$UUID" '$1==u{print $2}'); do
    [ "$(ps -o user= -p "$p" 2>/dev/null | tr -d ' ')" = "$WHO" ] && busy=1
  done
  [ $busy = 0 ] && break
  sleep 60
done
echo "$(date) GPU $GPU free of $WHO; running: $*"
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | grep "^$GPU,"
CUDA_VISIBLE_DEVICES=$GPU "$@"
echo "$(date) finished with exit code $?"
