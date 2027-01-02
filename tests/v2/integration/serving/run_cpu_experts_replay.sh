#!/usr/bin/env bash
# run_cpu_experts_replay.sh <v2_serving_batch_replay> <model> off|dynamic
# A serving session on two CUDA cards that share the experts with two CPU sockets: requests alone against the same requests together.
# The first six layers of the model are enough. The program starts its two ranks itself.
set -euo pipefail
program=$1 model=$2 movement=$3
if [ ! -f "$model" ]; then echo "REPLAY SKIPPED: $model is not there"; exit 0; fi
maintenance=(--moe-residency-maintenance "$movement")
if [ "$movement" = dynamic ]; then maintenance+=(--moe-residency-maintenance-window 128 --moe-residency-maintenance-max-window 128); fi
exec "$program" 5,130,1,33 24 -- -m "$model" -c 2048 --no-mtp --no-prefix-cache --parallel 4 --tp-allreduce-precision fp32 \
    --prefill-max-bucket-size 512 --moe-overlay-prefill-segment-rows 512 \
    --expert-tier 'main=cuda:0,cuda:1;priority=0;scope=rank_local;backend=nccl;expert_compute=tensor-sharded;max-experts-per-layer=192' \
    --expert-tier 'capacity=cpu:0,cpu:1;priority=10;scope=node_local;expert_compute=tensor-sharded' \
    --moe-continuation-dense-policy tensor-parallel --moe-routed-expert-residency rebalanced "${maintenance[@]}"
