#!/usr/bin/env bash
set -euo pipefail
STREAMING_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="${STREAMING_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"
export PYTHONUNBUFFERED=1
exec "${PYTHON_BIN:-python}" -m adacodec_streaming serve "$@"
