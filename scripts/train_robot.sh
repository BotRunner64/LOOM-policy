#!/usr/bin/env bash
# Run once per node. Reuse the same OUTPUT on resume. Each job gets fresh local state files.
set -euo pipefail
cd "$(dirname "$0")/.."
: "${DATA:?training catalog.parquet}" "${VAL_DATA:?validation catalog.parquet}" "${OUTPUT:?fresh or resumed robot run}" "${GEMMA:?Gemma snapshot}"
py=${PYTHON:-python}
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export TORCHINDUCTOR_COMPILE_THREADS=${TORCHINDUCTOR_COMPILE_THREADS:-4}
export PYTORCH_ALLOC_CONF=${PYTORCH_ALLOC_CONF:-expandable_segments:True}
test -r "$DATA"
test -r "$VAL_DATA"
if [[ ! -s "$OUTPUT/last.pt" ]]; then
    test -s "$GEMMA/model.safetensors" && test -s "$GEMMA/tokenizer.json" || exit 1
fi
# Use the full node. A multi-node job supplies PET_* to each launcher.
launcher=(--standalone)
if (( ${PET_NNODES:-1} > 1 )); then
    launcher=(--nnodes "$PET_NNODES" --node-rank "${PET_NODE_RANK:?}"
              --master-addr "${PET_MASTER_ADDR:?}" --master-port "${PET_MASTER_PORT:?}")
fi
cache_root=${CACHE_ROOT:-/dev/shm}
"$py" - "$DATA" "$cache_root" <<'PY'
import shutil, sys
from loom_data.catalog import trajectory_frames
frames = trajectory_frames(sys.argv[1])
needed = frames * 26 * 4 + 16 * 2**30
if shutil.disk_usage(sys.argv[2]).free < needed:
    sys.exit(f'Provide at least {needed / 2**30:.1f} GiB free on the node cache filesystem')
PY
cache=$(mktemp -d "$cache_root/loom.XXXXXXXX")
trap 'rm -f "$cache"/{states.bin,layouts.jsonl,layouts.tmp,lock}; rmdir "$cache"' EXIT
env -u RANK -u WORLD_SIZE "$py" -m torch.distributed.run "${launcher[@]}" \
    --nproc-per-node="${GPUS_PER_NODE:-8}" --module loom_policy train --require-cuda \
    --data "$DATA" --val-data "$VAL_DATA" --output "$OUTPUT" --node-cache "$cache" \
    --bucket-resolution --no-cudnn-sdpa --config configs/robot_pretrain_gbs4096.json \
    --set "gemma_weights=\"$GEMMA\"" "$@"
