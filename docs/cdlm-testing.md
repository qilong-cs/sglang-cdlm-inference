# Test and develop SIGMA

Start with the matching checkout and the runtime from
[installation Step 7](cdlm-installation.md#step-7--verify-the-installation).
Use Bash. CPU tests need the runtime dependencies and no model. GPU unit
tests need one assigned A100. Live tests also need the selected pinned
checkpoint and a free local port. Restore the absolute installation paths
`CDLM_SOURCE` and `CDLM_WORK` when opening a new terminal.

## Source development and verification

### Step 1 — Select the checkout and locate the implementation

```bash
cd "$CDLM_SOURCE"
conda activate "$CDLM_WORK/runtime"
export PYTHONPATH="$PWD/python"
python -B -c 'import sglang; print(sglang.__file__)'
```

Expect the import to resolve under the checkout's `python/sglang` directory.
The installed package provides the runtime dependencies. Source edits are
picked up through `PYTHONPATH`.

| Area | Location |
| --- | --- |
| Checkpoint loading, latent projection and model forward | [SIGMA model](../python/sglang/srt/models/nemotron_labs_sigma.py) |
| DDIM/DDPM schedules, request noise and diffusion steps | [Diffusion-Only algorithm](../python/sglang/srt/dllm/algorithm/sigma.py) |
| Diffusion drafting, greedy verification and accepted prefixes | [Self-Speculative algorithm](../python/sglang/srt/dllm/algorithm/sigma_self_spec.py) |
| Request lifecycle, clean or volatile KV, and committed output | [Scheduler](../python/sglang/srt/dllm/mixin/scheduler.py) and [request state](../python/sglang/srt/dllm/mixin/req.py) |
| CUDA Graph snapshots and replay buffers | [SIGMA optimizations](../python/sglang/srt/models/sigma_optimizations.py) |
| Runnable presets | [Example configurations](../examples/cdlm/) |

The scheduler commits Diffusion-Only output after block denoising and token
readout. Self-Speculative drafts a block, verifies it causally, and commits
only the accepted prefix and the next greedy token. To experiment with
settings, copy the selected YAML to a writable location and pass its path
through `--dllm-algorithm-config`. Use the matching checkpoint and algorithm.

### Step 2 — Run CPU unit tests

From the same shell, run the model, scheduler, benchmark and evaluator
checks. The commands report results in the terminal. Expect an `OK`
summary. CUDA and optional checkpoint tests may report skips.

```bash
CUDA_VISIBLE_DEVICES= python -B -m unittest discover -s test/registered/unit/models -p 'test_sigma_*.py'
CUDA_VISIBLE_DEVICES= python -B -m unittest discover -s test/registered/unit/dllm -p 'test_sigma_*.py'
CUDA_VISIBLE_DEVICES= python -B -m unittest discover -s test/registered/unit -p test_cdlm_aiperf.py
CUDA_VISIBLE_DEVICES= bash scripts/cdlm/run_evaluation.sh cpu
```

Resolve failures before running integration checks. CPU-only changes can
finish here when their affected tests pass.

### Step 3 — Run GPU unit tests when needed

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

From the source root, rerun the model suite with that GPU visible. The
same suite now exercises its CUDA cases. A CUDA skip means the corresponding
kernel behavior was not validated.

```bash
[[ "${CDLM_GPU:-}" =~ ^([0-9]+|GPU-[[:xdigit:]-]+)$ ]] &&
CUDA_VISIBLE_DEVICES="$CDLM_GPU" python -B -m unittest discover \
  -s test/registered/unit/models -p 'test_sigma_*.py'
```

### Step 4 — Run targeted server checks when needed

For Diffusion-Only, start an isolated server in Terminal 1 using the
[benchmark inference command](../scripts/cdlm/README.md#step-3--select-hardware-and-optionally-check-inference).
Set `SIGMA_DLLM_CONFIG="$CDLM_SOURCE/examples/cdlm/sigma_3b_reference.yaml"`
on that launch command to use eager mode. In Terminal 2 enter the checkout
root and activate the runtime before running the probe.

```bash
cd "$CDLM_SOURCE"
conda activate "$CDLM_WORK/runtime"
python -B test/manual/dllm/test_sigma_live.py --port 33600
```

Expect JSON with a passed status. The probe flushes the prefix cache. Use
only a dedicated server. Add `--static` or `--radix` only if that server
enables the corresponding mode. Stop it in Terminal 1 with Ctrl+C and
check that GPU usage returns to baseline.

For Self-Speculative, use the [model guide](cdlm-models.md#self-speculative-decoding)
with `PYTHONPATH="$CDLM_SOURCE/python"` set immediately before launch for
source verification. Compare eager and graph outputs under the same prompt,
seed and physical batch shape and inspect the reported graph counters.
The [demo graph check](../scripts/cdlm/demo/README.md#step-2--check-graph-execution-and-generation-quality)
provides a separate replay probe for Diffusion-Only.

### Step 5 — Verify the wheel or screen performance when needed

Use [the optional source build and installed smoke](cdlm-installation.md#optional--build-from-source)
for packaging changes. Run the installed smoke outside the checkout with
`PYTHONPATH` unset. Use [a bounded AIPerf screen](../scripts/cdlm/README.md#optional--run-a-single-bounded-screen)
for changes that could affect performance. Keep screen receipts separate
from published results and stop any test server before reusing its GPU.
