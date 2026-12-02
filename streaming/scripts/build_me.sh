#!/usr/bin/env bash
set -euo pipefail
STREAMING_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
exec "${PYTHON_BIN:-python}" -m pip install "${STREAMING_ROOT}/cpp" "$@"
