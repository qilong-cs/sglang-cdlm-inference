# Generation demo reproduction

This directory collects block-level generation traces for the Sigma inference
demo. The published run used Nemotron-Labs-Sigma-3B-Instruct revision
`057a0843f4979c1f8ef0182b194dd1133e85b764`, BF16, a single A100 80 GB,
DDIM with 32 updates per 32-token block, EDM sigma schedule with rho 7,
guidance 3.0, score temperature 0.3, self-conditioning and argmax readout.
Both paths used one request, seed 17, natural EOS and a maximum of 512
generated tokens. Radix reuse was disabled.

Trace collection writes the three prompts and chat template inputs to
`prompts.json` in the selected output directory. The source directory
includes the collector and the two published traces, `hf_run_03.jsonl`
and `combined_run_03.jsonl`.
The recorded run used graph cache capacity 16, three unmeasured warmup
requests, full-length graph coverage and replay probes. It ran three measured
requests and three trace-disabled controls per prompt and backend. Individual
backends may generate different text and lengths.

## Step 1 — Activate the runtime and prepare the checkpoint

Start after [installation verification](../../../docs/cdlm-installation.md#step-7--verify-the-installation).
You need the matching checkout, the runtime environment, Bash, and one idle
assigned A100. Restore the absolute installation paths in a new shell.
Choose an unused port and fresh output directory. `CDLM_MODEL` must be the
snapshot directory, `CDLM_GPU` an assigned physical index or GPU UUID, and
`CDLM_PORT` a free local port.

```bash
cd "$CDLM_SOURCE"
conda activate "$CDLM_WORK/runtime"
export PYTHONPATH="$PWD/python"
CDLM_MODEL="$(hf download nvidia/Nemotron-Labs-Sigma-3B-instruct \
  --revision 057a0843f4979c1f8ef0182b194dd1133e85b764 --quiet)"
```

List the GPUs first.

```bash
nvidia-smi -L
```

**Replace `YOUR_ASSIGNED_GPU` with the index or `GPU-…` UUID of one idle
A100 assigned to you before running this block.** Run the next command only
after setting the device.

```bash
export CDLM_GPU='YOUR_ASSIGNED_GPU'
```

**Replace `YOUR_FREE_PORT` with an unused local port number** before
running this block. The collector will use it for its native server.

```bash
export CDLM_PORT='YOUR_FREE_PORT'
```

Set a fresh output directory from the source root.

```bash
export DEMO_OUT="$PWD/artifacts/cdlm/demo-ddim32"
set -o pipefail
```

## Step 2 — Check graph execution and generation quality

Run from the repository root. The collector starts and stops a dedicated
native server itself on the selected GPU and port. It runs HF and native
sequentially and validates the native graph execution.

```bash
[[ "${CDLM_GPU:-}" =~ ^([0-9]+|GPU-[[:xdigit:]-]+)$ ]] &&
[[ "${CDLM_PORT:-}" =~ ^[0-9]+$ ]] &&
python -B scripts/cdlm/demo/collect_generation_demo.py \
  --mode graph --sampler ddim --steps 32 --model "$CDLM_MODEL" \
  --gpu "$CDLM_GPU" --port "$CDLM_PORT" --output "${DEMO_OUT}_graph"

[[ "${CDLM_GPU:-}" =~ ^([0-9]+|GPU-[[:xdigit:]-]+)$ ]] &&
[[ "${CDLM_PORT:-}" =~ ^[0-9]+$ ]] &&
python -B scripts/cdlm/demo/collect_generation_demo.py \
  --mode smoke --sampler ddim --steps 32 --model "$CDLM_MODEL" \
  --gpu "$CDLM_GPU" --port "$CDLM_PORT" --output "$DEMO_OUT"

less "$DEMO_OUT/smoke/report.md"
```

## Step 3 — Collect and validate all traces

After both checks pass and you have inspected all six smoke responses, run the full collection and validate
its outputs offline. Choose a different port if the prior server has not
released it.

```bash
[[ "${CDLM_GPU:-}" =~ ^([0-9]+|GPU-[[:xdigit:]-]+)$ ]] &&
[[ "${CDLM_PORT:-}" =~ ^[0-9]+$ ]] &&
python -B scripts/cdlm/demo/collect_generation_demo.py \
  --mode full --sampler ddim --steps 32 --quality-approved \
  --model "$CDLM_MODEL" --gpu "$CDLM_GPU" --port "$CDLM_PORT" \
  --output "$DEMO_OUT"

CUDA_VISIBLE_DEVICES= python -B scripts/cdlm/demo/collect_generation_demo.py \
  --mode validate --output "$DEMO_OUT"
```

The previous entry point `scripts/cdlm/collect_generation_demo.py` remains
available. To compare against a locally available earlier run, pass
`--baseline /path/to/run` to validation. Offline validation requires no model execution.

## Step 4 — Inspect the trace and release resources

Expect offline validation to exit successfully and the collector to stop
its server. If a step fails, inspect the server log before continuing.
Use Ctrl+C to interrupt collection, then check the assigned GPU with
`nvidia-smi` and verify the selected port is free before retrying.

The output directory contains `prompts.json`, `metadata.json`,
`summary.csv`, `validation.json`, `report.md`, complete `responses/`
and `traces/<prompt>/<backend>_run_<n>.jsonl`. The server log is kept next
to the output directory for diagnostics.

Each trace starts at request submission and records the monotonic host
nanosecond timestamp and request-relative elapsed time. A block event includes
new and cumulative token IDs, cumulative decoded text and EOS state.
The HF block mark follows existing output materialization. The native mark is
recorded at the scheduler's block commit. HF is measured in-process, while
native request completion includes local HTTP. The client receives the full
response at completion. Prefill and per-block client-visible times are
unavailable and recorded as null. No per-token timestamps are synthesized.

For native collection, `SGLANG_DLLM_TRACE_REQUEST_PREFIX` enables optional
scheduler logging for matching request IDs only. The collector sets it on its
dedicated server. Normal execution leaves it unset. Full collection checks
that graph replay succeeded for every measured request and preserves diagnostic
receipts if a check fails.

The representative traces are stored next to this guide as
[HF run 03](hf_run_03.jsonl) and [Combined run 03](combined_run_03.jsonl).
They contain the experimental timeline used for the DDIM-32 demonstration.
Full experiment archives and rendered video are outside the code release.
