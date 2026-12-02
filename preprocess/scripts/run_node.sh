#!/usr/bin/env bash
set -euo pipefail
PREPROCESS_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
exec "${PYTHON_BIN:-python3}" "${PREPROCESS_ROOT}/scripts/run_node.py" "$@"
