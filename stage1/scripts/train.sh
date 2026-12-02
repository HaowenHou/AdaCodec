#!/usr/bin/env bash
# Run from an activated environment containing the dependencies in pyproject.toml.
set -euo pipefail

STAGE1_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
NNODES="${NNODES:-1}"
NODE_RANK="${NODE_RANK:-0}"
NPROC_PER_NODE="${NPROC_PER_NODE:-1}"
MASTER_PORT="${MASTER_PORT:-29500}"

if [[ "${1:-}" == "--help" ]]; then
  cat <<'EOF'
Usage: bash /absolute/path/to/stage1/scripts/train.sh [Hydra overrides...]
Environment: PYTHON_BIN, NPROC_PER_NODE (default 1), NNODES (default 1), NODE_RANK,
             MASTER_ADDR, MASTER_PORT, RUN_ID, OUTPUT_DIR.
Multi-node runs require MASTER_ADDR and a shared RUN_ID or OUTPUT_DIR.
EOF
  exit 0
fi

for value in "$NNODES" "$NPROC_PER_NODE"; do
  [[ "$value" =~ ^[1-9][0-9]*$ ]] || { echo "NNODES and NPROC_PER_NODE must be positive integers" >&2; exit 2; }
done
[[ "$NODE_RANK" =~ ^[0-9]+$ && "$NODE_RANK" -lt "$NNODES" ]] || { echo "NODE_RANK must be in [0, NNODES)" >&2; exit 2; }
if (( NNODES > 1 )); then
  : "${MASTER_ADDR:?Set MASTER_ADDR for multi-node training}"
  if [[ -z "${RUN_ID:-}" && -z "${OUTPUT_DIR:-}" ]]; then
    echo "Set the same RUN_ID or OUTPUT_DIR on every node" >&2
    exit 2
  fi
fi

export PYTHONPATH="${STAGE1_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"
export PYTHONUNBUFFERED=1
cd "$STAGE1_ROOT"
args=("$@")
if [[ -n "${OUTPUT_DIR:-}" ]]; then
  args+=("output_dir=${OUTPUT_DIR}")
fi
if (( NNODES == 1 && NPROC_PER_NODE == 1 )); then
  exec "$PYTHON_BIN" "$STAGE1_ROOT/scripts/train.py" "${args[@]}"
elif (( NNODES == 1 )); then
  exec "$PYTHON_BIN" -m torch.distributed.run --standalone \
    --nnodes=1 --nproc_per_node="$NPROC_PER_NODE" \
    "$STAGE1_ROOT/scripts/train.py" "${args[@]}"
else
  exec "$PYTHON_BIN" -m torch.distributed.run \
    --nnodes="$NNODES" --node_rank="$NODE_RANK" --nproc_per_node="$NPROC_PER_NODE" \
    --master_addr="$MASTER_ADDR" --master_port="$MASTER_PORT" \
    "$STAGE1_ROOT/scripts/train.py" "${args[@]}"
fi
