#!/usr/bin/env bash
# Assign each profile to exactly one GPU and reserve a pair of ports per lane.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
workload=${1:?Specify synthetic or sharegpt}
out=${2:?Specify output directory}
phase=${3:-formal}
python=${SIGMA_TARGET_PYTHON:-python}
client=${CDLM_AIPERF_CLIENT:-aiperf}
IFS=, read -ra gpus <<< "${CDLM_GPUS:?Specify comma-separated assigned GPU indices or GPU UUIDs}"
[[ ${#gpus[@]} -ge 1 && $(printf '%s\n' "${gpus[@]}" | sort -u | wc -l) == "${#gpus[@]}" ]]
for gpu in "${gpus[@]}"; do
  if [[ ! "$gpu" =~ ^([0-9]+|GPU-[[:xdigit:]-]+)$ ]]; then
    printf '%s\n' "CDLM_GPUS must contain only GPU indices or GPU UUIDs." >&2
    exit 2
  fi
done
base=${CDLM_BASE_PORT:-33600}
args=(--output "$out" --client "$client")
prepare=()
case "$workload" in
  synthetic) ;;
  sharegpt)
    args+=(--dataset sharegpt)
    prepare+=(--dataset-file "${SHAREGPT_SOURCE:?Specify a local ShareGPT V3 JSON file}")
    if [[ ! -r "$SHAREGPT_SOURCE" || ! -f "$SHAREGPT_SOURCE" ]]; then
      printf 'SHAREGPT_SOURCE must point to a readable file. See scripts/cdlm/README.md.\n' >&2
      exit 2
    fi
    if [[ -n ${SHAREGPT_REVISION:-} ]]; then prepare+=(--dataset-revision "$SHAREGPT_REVISION"); fi
    ;;
  *) exit 2 ;;
esac
seeds=(17 18 19)
options=()
case "$phase" in
  formal) ;;
  screen) seeds=(17); options+=(--screen) ;;
  mock) seeds=(17); options+=(--mock) ;;
  *) exit 2 ;;
esac
export PYTHONPATH="$PWD/python" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export HF_MODULES_CACHE="$PWD/artifacts/cdlm/aiperf/preparation-modules"
runner=( "$python" -B scripts/cdlm/benchmark_aiperf.py )
"${runner[@]}" prepare "${args[@]}" "${prepare[@]}" --repeats "${seeds[@]}"
lane() {
  local i=$1 port=$((base + 2*$1)) child= seed c job=0 failed=0
  trap 'if [[ -n "$child" ]]; then kill -TERM "$child" 2>/dev/null || true; wait "$child" || true; fi; exit 143' TERM
  for seed in "${seeds[@]}"; do
    for c in 32 16 8 4 2 1; do
      if (( job % ${#gpus[@]} == i )); then
        "${runner[@]}" run "${args[@]}" "${options[@]}" --gpu "${gpus[i]}" \
          --port "$port" --upstream-port "$((port + 1))" --concurrency "$c" --repeats "$seed" &
        child=$!
        wait "$child" || failed=1
        child=
      fi
      job=$((job + 1))
    done
  done
  return "$failed"
}
pids=()
trap 'if (( ${#pids[@]} )); then kill -TERM "${pids[@]}" 2>/dev/null || true; wait || true; fi; exit 130' INT TERM
for index in "${!gpus[@]}"; do
  lane "$index" >"$out/$phase-gpu-${gpus[index]}-$(date -u +%Y%m%dT%H%M%SZ)-$$.log" 2>&1 &
  pids+=("$!")
done
failed=0
for index in "${!pids[@]}"; do
  wait "${pids[index]}" || failed=1
  unset 'pids[index]'
done
exit "$failed"
