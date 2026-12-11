#!/usr/bin/env bash
set -euo pipefail

if (( $# > 1 )); then
    echo "Usage: bash train_c0_local.sh [--preflight-only]" >&2
    exit 2
fi
case "${1:-}" in
    ""|--preflight-only) ;;
    -h|--help)
        echo "Usage: bash train_c0_local.sh [--preflight-only]"
        echo "See cancer_v2/README.md for local training options."
        exit 0
        ;;
    *)
        echo "Usage: bash train_c0_local.sh [--preflight-only]" >&2
        exit 2
        ;;
esac

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

python_bin="${PYTHON_BIN:-python}"
data="${TRAIN_DATA:-data/cancer_v2/train_50pct_wu_holdout}"
subsets="${TRAIN_SUBSETS:-data/cancer_v2/shared_split_wu_holdout/pilot_10x}"
fraction="${TRAIN_FRACTION:-0.50}"
config="${TRAIN_CONFIG:-config.yaml}"
output="${TRAIN_OUTPUT:-runs/c0b_local_$(date +%Y%m%d_%H%M%S)_$$}"
device="${TRAIN_DEVICE:-cuda}"
gpu_count="${TRAIN_GPUS:-1}"
accum_steps="${TRAIN_GRAD_ACCUM_STEPS:-1}"
batch_size="${TRAIN_BATCH_SIZE:-}"

if [[ ! $gpu_count =~ ^[1-9][0-9]*$ || ! $accum_steps =~ ^[1-9][0-9]*$ ]]; then
    echo "TRAIN_GPUS and TRAIN_GRAD_ACCUM_STEPS must be positive integers." >&2
    exit 2
fi
case "$device" in
    cuda) ;;
    cpu)
        if (( gpu_count > 1 )); then
            echo "TRAIN_GPUS above 1 requires TRAIN_DEVICE=cuda." >&2
            exit 2
        fi
        ;;
    *)
        echo "TRAIN_DEVICE must be cuda or cpu." >&2
        exit 2
        ;;
esac
if [[ -z $batch_size ]]; then
    microbatches_per_update=$((gpu_count * accum_steps))
    if (( 8 % microbatches_per_update != 0 )); then
        echo "Set TRAIN_BATCH_SIZE explicitly for this GPU and accumulation configuration." >&2
        exit 2
    fi
    batch_size=$((8 / microbatches_per_update))
fi
if [[ ! $batch_size =~ ^[1-9][0-9]*$ ]]; then
    echo "TRAIN_BATCH_SIZE must be a positive integer." >&2
    exit 2
fi

for path in "$config" "$data"/{counts.npz,cells.csv,genes.csv,provenance.json} "$subsets/manifest_info.json"; do
    if [[ ! -r $path ]]; then
        echo "Required file is missing or unreadable: $path" >&2
        exit 1
    fi
done

"$python_bin" -u subsets.py cancer-v2 preflight "$subsets" --bundle "$data" --fraction "$fraction"
if [[ ${1:-} == --preflight-only ]]; then
    exit 0
fi

if [[ $device == cuda ]]; then
    "$python_bin" - "$gpu_count" <<'PY'
import sys

import torch

requested = int(sys.argv[1])
visible = torch.cuda.device_count() if torch.cuda.is_available() else 0
if visible < requested:
    raise SystemExit(f"PyTorch can use {visible} CUDA GPU(s). TRAIN_GPUS requests {requested}.")
PY
fi

echo "===== HGT SSL: local Cancer v2 C0-B (K=512) ====="
echo "Data: $data"
echo "Subsets: $subsets"
echo "Training fraction: $fraction"
echo "Output: $output"
echo "Device: $device"
echo "Processes: $gpu_count"
echo "Cells per process per forward pass: $batch_size"
echo "Gradient accumulation steps: $accum_steps"
echo "Effective batch size: $((batch_size * gpu_count * accum_steps))"

args=("$data" "$output" --config "$config" --variant C0-B --device "$device"
      --train-fraction "$fraction" --subsets "$subsets" --batch-size "$batch_size" --grad-accum-steps "$accum_steps")
if [[ -n ${TRAIN_EPOCHS:-} ]]; then
    args+=(--epochs "$TRAIN_EPOCHS")
fi
if [[ -n ${TRAIN_MAX_STEPS:-} ]]; then
    args+=(--max-train-steps "$TRAIN_MAX_STEPS")
fi
if (( gpu_count > 1 )); then
    exec "$python_bin" -u -m torch.distributed.run --standalone --nnodes=1 --nproc-per-node="$gpu_count" train.py "${args[@]}"
fi
exec "$python_bin" -u train.py "${args[@]}"
