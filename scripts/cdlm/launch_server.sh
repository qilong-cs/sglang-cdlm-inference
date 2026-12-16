#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
gpu=${1:?Specify a GPU index or UUID}
mode=${2:?Specify I1, I8, or C8}
port=${3:?Specify a free port}
model=${4:?Specify a local Sigma snapshot}
if [[ ! "$gpu" =~ ^([0-9]+|GPU-[[:xdigit:]-]+)$ ]]; then
  printf '%s\n' "Specify exactly one assigned GPU index or GPU UUID." >&2
  exit 2
fi
if [[ ! -f "$model/config.json" || ! -f "$model/tokenizer.json" ]]; then
  printf 'Model snapshot %s must contain config.json and tokenizer.json. See docs/cdlm-models.md.\n' "$model" >&2
  exit 2
fi
case "$mode" in
  I1) capacity=1; static=0 ;;
  I8) capacity=8; static=1 ;;
  C8) capacity=8; static=0 ;;
  *) exit 2 ;;
esac
if [[ -n ${5:-} ]]; then
  [[ "$mode" == C8 && "$5" == 1 ]] || exit 2
  capacity=1
fi
export CUDA_VISIBLE_DEVICES="$gpu" SIGMA_STATIC_BENCHMARK="$static"
export PYTHONPATH="$root/python"
exec "${SIGMA_TARGET_PYTHON:-python}" -B -m sglang.launch_server \
  --model-path "$model" --trust-remote-code --dtype bfloat16 --attention-backend triton \
  --dllm-algorithm SigmaDiffusion --dllm-algorithm-config "${SIGMA_DLLM_CONFIG:-$root/examples/cdlm/ddim8.yaml}" \
  --host 127.0.0.1 --port "$port" --max-running-requests "$capacity" \
  --context-length "${SIGMA_CONTEXT_LENGTH:-2048}" --mem-fraction-static "${SIGMA_MEM_FRACTION_STATIC:-0.7}"
