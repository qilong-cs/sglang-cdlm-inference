#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
export PYTHONPATH="$root/python:$root/scripts/cdlm"
exec "${CDLM_PYTHON:-python}" -B -m cdlm_evaluation.cli "$@"
