# SIGMA model and inference guide

Use these workflows after [verifying the installed runtime](cdlm-installation.md#step-7--verify-the-installation).
You need the matching source checkout for YAML, an assigned A100, network
access for the selected checkpoint, and Bash and curl. Each workflow ends
by releasing the GPU and server port.

## Diffusion-Only Decoding

Use **Sigma-3B Base** to continue a text prefix with `/generate`. The
response contains the continuation. Use **Sigma-3B Instruct** to answer
instructions with `/v1/chat/completions`. Pass structured `messages` so
the server applies the checkpoint's chat template and supplies the
assistant turn. The examples below walk through Base first, then restart
the server with Instruct on the same GPU and port.

### Sigma-3B Base — Text completion

#### Step 1 — Activate the runtime and download Base

Run in Terminal 1. In a new shell, restore the `CDLM_SOURCE` and
`CDLM_WORK` paths from [installation Step 7](cdlm-installation.md#step-7--verify-the-installation).

```bash
conda activate "$CDLM_WORK/runtime"
unset PYTHONPATH
export CDLM_MODEL="$(hf download nvidia/Nemotron-Labs-Sigma-3B \
  --revision 7eff02e0b72dace46d9084430330c192bf5a4386 --quiet)"
echo "$CDLM_MODEL"
```

Expect the path to the pinned Base snapshot.

#### Step 2 — Start the Base server

Use one idle A100 assigned to you and make sure port 33600 is free.
List the GPUs first.

```bash
nvidia-smi -L
```

Replace the placeholder with your assigned GPU index or UUID before running
this block.

```bash
export CDLM_GPU='YOUR_ASSIGNED_GPU'
```

Then launch from Terminal 1. Keep it open.

```bash
[[ "${CDLM_GPU:-}" =~ ^([0-9]+|GPU-[[:xdigit:]-]+)$ ]] &&
test -f "$CDLM_MODEL/config.json" &&
test -f "$CDLM_MODEL/tokenizer.json" &&
CUDA_VISIBLE_DEVICES="$CDLM_GPU" python -m sglang.launch_server \
  --model-path "$CDLM_MODEL" --trust-remote-code --dtype bfloat16 \
  --attention-backend triton --dllm-algorithm SigmaDiffusion \
  --dllm-algorithm-config "$CDLM_SOURCE/examples/cdlm/sigma_3b_optimized.yaml" \
  --host 127.0.0.1 --port 33600
```

#### Step 3 — Complete a text prefix

In Terminal 2 on the same host, confirm that the server responds before
sending the request. Terminal 2 only needs curl.

```bash
curl --fail --silent --show-error --output /dev/null \
  --write-out 'HTTP %{http_code}\n' http://127.0.0.1:33600/health
```

Once the check returns HTTP 200, send an unfinished sentence.

```bash
curl --fail-with-body http://127.0.0.1:33600/generate \
  -H 'Content-Type: application/json' \
  -d '{"text":"The sky appears blue because","sampling_params":{"temperature":0,"sampling_seed":17,"max_new_tokens":128}}'
```

Observed response excerpt

>  of the scattering of light rays. Blue light has a shorter wavelength and higher frequency than red or yellow light, and therefore it is more scattered back into the atmosphere than other colors of light. ...

The request returned 128 output tokens with seed 17 and
`meta_info.finish_reason.type: length`. The continuation repeated itself
later in the response. This example shows how Base extends a prefix.

### Sigma-3B Instruct — Chat

#### Step 1 — Stop the current server

Press Ctrl+C in Terminal 1 and wait for the server to exit. Keep the same
Conda environment, `CDLM_SOURCE`, and `CDLM_GPU`.

#### Step 2 — Switch to the Instruct checkpoint

In Terminal 1, set `CDLM_MODEL` to the pinned Instruct snapshot.

```bash
export CDLM_MODEL="$(hf download nvidia/Nemotron-Labs-Sigma-3B-instruct \
  --revision 057a0843f4979c1f8ef0182b194dd1133e85b764 --quiet)"
echo "$CDLM_MODEL"
```

Expect the Instruct snapshot path. To switch back later, stop the active
server, run the Base download block again, and restart with the same
launch command.

#### Step 3 — Restart the server

Run the same [launch block from Base Step 2](#step-2--start-the-base-server)
in Terminal 1. It reads the new `CDLM_MODEL` and reuses the same GPU,
port, algorithm, and DDIM-32 preset. In Terminal 2, repeat the health
check and wait for HTTP 200.

#### Step 4 — Send a chat message

```bash
curl --fail-with-body http://127.0.0.1:33600/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "messages": [
      {"role": "user", "content": "Explain why the sky appears blue."}
    ],
    "temperature": 0,
    "max_tokens": 512
  }'
```

Observed assistant response excerpt

> The sky appears blue due to a phenomenon called **Rayleigh scattering**, which occurs when sunlight interacts with small particles in the atmosphere, such as nitrogen and oxygen. ...

The observed chat had 24 prompt tokens and 407 completion tokens.
It ended with `choices[0].finish_reason: stop` and `matched_stop: 11`
(the checkpoint's `<|im_end|>` token), within the 512-token budget.
The request leaves the seed unset, so the exact wording and length can vary.
Press Ctrl+C in Terminal 1 when finished.

### Diffusion-Only presets

Both checkpoints use 32-token diffusion blocks and support DDIM and DDPM.
Base uses tokenizer EOS 2. Instruct uses tokenizer EOS 11 and also lists
EOS 2 in its model config. Keep the tokenizer and configuration with the
matching weights.

The optimized and eager reference presets use DDIM-32, EDM sigma, CFG 3,
and score temperature 0.3. The optimized preset enables packed and fused
execution. Its persistent CUDA Graph path is available for eligible
batches of at most two requests. Larger batches use the eager step path.
Use `examples/cdlm/sigma_3b_reference.yaml` to run the eager reference,
or `examples/cdlm/ddim8.yaml` for the DDIM-8 installation smoke preset.

See the [inference and benchmark runbook](../scripts/cdlm/README.md) for
direct Hugging Face inference, Synthetic and ShareGPT, and offline scoring.

## Self-Speculative Decoding

Start with the installed runtime and matching checkout. Use a separate
terminal or stop the Diffusion-Only server before reusing its port and GPU.

### Step 1 — Choose the distilled checkpoint and preset

Use the self-spec checkpoint with the greedy `SigmaSelfSpec` algorithm. This
preset groups up to four requests and captures the 32-position draft,
33-position fused bonus plus draft, and 32-position causal verification on
one BF16 GPU with Triton attention. Choose an idle assigned GPU and ensure
port 33600 is free.

### Step 2 — Activate the runtime and download the checkpoint

In Terminal 1, restore `CDLM_WORK` and `CDLM_SOURCE` from the installation
paths if needed.

```bash
conda activate "${CDLM_WORK:?Set CDLM_WORK as in the installation guide}/runtime"
unset PYTHONPATH
spec="$(hf download nvidia/Nemotron-Labs-Sigma-distill-spec-3B \
  --revision 9769b2d388000e0ff61736d26359074efbf0dc9d --quiet)"
```

### Step 3 — Start the Self-Speculative server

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

Start the server in Terminal 1 and wait for the readiness message.

```bash
[[ "${CDLM_GPU:-}" =~ ^([0-9]+|GPU-[[:xdigit:]-]+)$ ]] &&
test -f "$spec/config.json" && \
CUDA_VISIBLE_DEVICES="$CDLM_GPU" python -m sglang.launch_server \
  --model-path "$spec" --trust-remote-code --dtype bfloat16 \
  --attention-backend triton --dllm-algorithm SigmaSelfSpec \
  --dllm-algorithm-config "${CDLM_SOURCE:?Set CDLM_SOURCE to the extracted checkout}/examples/cdlm/sigma_3b_self_spec.yaml" \
  --max-running-requests 4 --host 127.0.0.1 --port 33600
```

Set `temperature: 0` when generating. For a matched eager run, copy the
preset and set `draft_cuda_graphs` and `verify_cuda_graphs` to `false`.
`/server_info` exposes per-phase captures, cache hits, and eager fallbacks
under `internal_states[].sigma_self_spec_graphs`. A full cache keeps its
existing graphs available and handles new shapes in eager mode.

### Step 4 — Send a chat request and stop the server

After the server is ready, send this request from Terminal 2 on the same
host. Terminal 2 only needs curl. The messages use the distilled
checkpoint's chat template. This example requests greedy decoding and
passes the stop strings `<extra_id_1>` and `$end`.

```bash
curl --fail-with-body http://127.0.0.1:33600/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "messages": [
      {"role": "user", "content": "Explain how solar panels convert sunlight into electricity."}
    ],
    "temperature": 0,
    "max_tokens": 512,
    "stop": ["<extra_id_1>", "$end"]
  }'
```

Observed assistant response excerpt

> Solar panels, also known as photovoltaic (PV) panels, convert sunlight into electricity through a process called the photovoltaic effect. Here's a step-by-step explanation of how this works:
>
> 1. **Photon Absorption**: When sunlight hits a solar panel, the photons (particles of light) in the sunlight are absorbed by the solar cells, which are made of semiconductor materials like silicon.
>
> ...
>
> In summary, solar panels convert sunlight into electricity by absorbing photons, exciting electrons, creating an electric field, generating a current, and converting DC to AC for use in electrical systems.

The observed response reported 19 prompt tokens and 284 completion tokens.
It ended with `finish_reason: stop` and `matched_stop: "<extra_id_1>"`,
within the 512-token budget. Press Ctrl+C in Terminal 1 when finished.

| Setting | Diffusion-Only Decoding | Self-Speculative Decoding |
| --- | --- | --- |
| Algorithm | `SigmaDiffusion` | `SigmaSelfSpec` |
| Sampling | `sampler: ddim` or `ddpm`. `steps` is a positive integer. | Greedy verification and one diffusion draft call per round. |
| Schedule | `edm_sigma` or `log_snr`. The checked-in optimized preset uses `edm_sigma`. | The distilled checkpoint defines its draft contract. |
| Batch and cache | Depends on preset and graph eligibility. | TP1, PP1, BF16, Triton, one to four running requests, Radix cache and chunked prefill disabled. |
| Output budget | `sampling_params.max_new_tokens` for native completion or `max_tokens` for chat. | `max_tokens` for the chat example above. |

Set context length to accommodate the input and output budget. Use the
tokenizer from the matching checkpoint. The measured hardware was A100
for Diffusion-Only Decoding and H200 for the reported Self-Speculative
benchmarks. See the [benchmark guide](../scripts/cdlm/README.md) for scope.
