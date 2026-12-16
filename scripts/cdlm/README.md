# Sigma inference and AIPerf

Use this guide to run a native request, reproduce the Synthetic or ShareGPT
performance matrix, or run standalone quality evaluation. Start with the
matching checkout and a runtime that passed
[installation Step 7](../../docs/cdlm-installation.md#step-7--verify-the-installation).
GPU workflows need an assigned idle A100 80 GB, Bash and free local ports.
Restore the recorded absolute `CDLM_SOURCE` and `CDLM_WORK` in new terminals.

## Diffusion-Only benchmark workflow

### Step 1 — Prepare the runtime and benchmark client

Run from the checkout root. Install AIPerf and plotting dependencies in a
separate environment. Expect an executable AIPerf client path.

```bash
cd "$CDLM_SOURCE"
conda activate "$CDLM_WORK/runtime"
export SIGMA_TARGET_PYTHON="$CDLM_WORK/runtime/bin/python"
export PATH="$CDLM_WORK/runtime/bin:$PATH"
conda create --prefix "$CDLM_WORK/aiperf" python=3.12 pip -y
"$CDLM_WORK/aiperf/bin/python" -m pip install -r scripts/cdlm/requirements-aiperf.txt
export CDLM_AIPERF_CLIENT="$CDLM_WORK/aiperf/bin/aiperf"
test -x "$CDLM_AIPERF_CLIENT"
export CDLM_BASE_PORT=33600
```

### Step 2 — Prepare the checkpoint and workload

Use the pinned Instruct checkpoint below and the public ShareGPT
V3 cleaned split at SHA-256
`35f0e213ce091ed9b9af2a1f0755e9d39f9ccec34ab281cd4ca60d70f6479ba4`.
Each GPU must be an idle, assigned A100 80 GB. The lane command takes an
explicit list of physical devices. It assigns each concurrency/seed pair to
exactly one GPU and uses two distinct ports per lane.

Synthetic needs only the model. For ShareGPT, also download and verify the
dataset with the second block. Stop if checksum verification fails.

```bash
export CDLM_MODEL="$(hf download nvidia/Nemotron-Labs-Sigma-3B-instruct \
  --revision 057a0843f4979c1f8ef0182b194dd1133e85b764 --quiet)"
test -f "$CDLM_MODEL/config.json"
```

```bash
export SHAREGPT_REVISION=745745a
export SHAREGPT_SOURCE="$(hf download anon8231489123/ShareGPT_Vicuna_unfiltered \
  ShareGPT_V3_unfiltered_cleaned_split.json --repo-type dataset --revision "$SHAREGPT_REVISION" --quiet)"
printf '%s  %s\n' 35f0e213ce091ed9b9af2a1f0755e9d39f9ccec34ab281cd4ca60d70f6479ba4 "$SHAREGPT_SOURCE" |
  sha256sum --check
```

Choose one GPU assigned to you and set `CDLM_GPU` to its host index or
`GPU-…` UUID. Use your resource allocation or `nvidia-smi -L` to identify it.
A single exposed device is logical `cuda:0` inside the server. Leave devices
outside your allocation unselected. Choose an available local port range.

### Step 3 — Select hardware and optionally check inference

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

Optionally start a native server in Terminal 1. Wait for readiness, then
send the curl request from Terminal 2. Expect JSON containing `output_ids`.
Stop with Ctrl+C in Terminal 1.

```bash
[[ "${CDLM_GPU:-}" =~ ^([0-9]+|GPU-[[:xdigit:]-]+)$ ]] &&
SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION=0 \
  bash scripts/cdlm/launch_server.sh "$CDLM_GPU" C8 33600 "$CDLM_MODEL"

```

Terminal 2

```bash
curl --fail-with-body http://127.0.0.1:33600/generate \
  -H 'Content-Type: application/json' \
  -d '{"text":"What is 2+2?","sampling_params":{"max_new_tokens":64,"sampling_seed":17,"temperature":0}}'

```

After stopping the server, optionally run the HF reference in Terminal 1.

```bash
CUDA_VISIBLE_DEVICES="$CDLM_GPU" "$SIGMA_TARGET_PYTHON" -B scripts/cdlm/run_hf_reference.py \
  --model "$CDLM_MODEL" 'What is 2+2?' 'What is the smallest prime?'
```

### Step 4 — Run mock checks and GPU screens

Set `CDLM_GPUS` to the comma-separated host indices or UUIDs you are authorized
to use. A single device runs the same matrix serially. Multiple devices run
independent lanes, with two consecutive ports per device and one device per
profile. The runner uses only the explicit list. The lane runner prepares Synthetic inputs automatically and reads the
pinned file for ShareGPT. Run the lines for your selected workload. The
runner starts and stops its own backends. Stop at any failed check.

```bash
export CDLM_GPUS="${CDLM_GPU:?Set CDLM_GPU in Step 3}"
```

For multiple lanes, replace the placeholder in this separate block with
your comma-separated list of assigned GPU indices or UUIDs. Use no spaces.
For a single GPU, keep the value set above and skip this block.

```bash
export CDLM_GPUS='YOUR_ASSIGNED_GPU_LIST'
```

HF1 and HF8 use the Hugging Face
reference with singleton and static batch-cap-8 execution, respectively.
I1 and I8 use native intra-request optimizations with the same respective
batch limits. C8 uses native optimizations and continuous batching with
maximum batch size 8.

```bash
SYNTH=artifacts/cdlm/aiperf/ddim8-synthetic
SHARE=artifacts/cdlm/aiperf/ddim8-sharegpt
bash scripts/cdlm/run_aiperf_lanes.sh synthetic "$SYNTH" mock
bash scripts/cdlm/run_aiperf_lanes.sh sharegpt "$SHARE" mock
bash scripts/cdlm/run_aiperf_lanes.sh synthetic "$SYNTH" screen
bash scripts/cdlm/run_aiperf_lanes.sh sharegpt "$SHARE" screen
```

### Step 5 — Estimate runtime and run the selected matrix

Run the estimate for the completed screen before starting the corresponding
formal sweep. Use the same output paths so the runner can reuse receipts.

```bash
"$SIGMA_TARGET_PYTHON" -B scripts/cdlm/benchmark_aiperf.py estimate --output "$SYNTH"
"$SIGMA_TARGET_PYTHON" -B scripts/cdlm/benchmark_aiperf.py estimate --output "$SHARE" --dataset sharegpt

bash scripts/cdlm/run_aiperf_lanes.sh synthetic "$SYNTH" formal
bash scripts/cdlm/run_aiperf_lanes.sh sharegpt "$SHARE" formal
```

### Step 6 — Generate reports and release resources

Wait for the selected formal job to finish before running its report
command. A complete report includes CSV/JSON summaries and figures under a new `report-<id>/` directory
in the selected workload output.

```bash
"$CDLM_WORK/aiperf/bin/python" -B scripts/cdlm/benchmark_aiperf.py report --output "$SYNTH" --require-complete
"$CDLM_WORK/aiperf/bin/python" -B scripts/cdlm/benchmark_aiperf.py report --output "$SHARE" --dataset sharegpt --require-complete
```

Each workload contains 30 cells and 90 profiles. Modes are HF1, I1, HF8, I8
and C8, client concurrency is 1, 2, 4, 8, 16 and 32, and seed repeats are 17,
18 and 19. The synthetic protocol fixes 256 prompt and output tokens. ShareGPT
applies the checkpoint chat template to one human turn, preserves natural EOS
and uses a 512-token cap. Both use DDIM-8 with the EDM sigma schedule. Native
execution uses Triton and BF16. HF uses BF16 and PyTorch SDPA dispatch.

A profile times the closed-loop client from the first measured send to the last
receipt, with warmup excluded. Aggregate throughput uses returned native token
IDs. Reports give repeat-level request and latency values, matched throughput
ratios and figures with sample standard deviation. Mean individual TPS and
total tokens divided by summed request latency are distinct statistics.
Generation-only TPS across backends is unavailable. These are controlled replay
measurements.

Use the same formal command to resume. Each new attempt gets a unique directory
and successful compatible receipts are reused. To retry a particular cell, run
`benchmark_aiperf.py run` with the same `--output`, workload options and
`--client`, plus a single `--modes`, `--concurrency`, `--repeats`, an authorized
`--gpu` and two available ports. Inspect `validity.json` and the native/ingress
logs on failure. The controller cleans up the server processes it starts on
normal exit or interrupt. Monitor with `nvidia-smi` and the per-lane logs in
the selected output directory. Publish only reviewed compact summaries and figures.

### Optional — Run a single bounded screen

Before the formal sweep, use seed 17 to screen all five Synthetic modes,
ShareGPT HF1 and I1 at C1, and ShareGPT HF8 and I8 at C8. Screen C32 once
per mode and workload on the intended release stack to check queue drain,
request accounting and timeout headroom. Use `benchmark_aiperf.py run --screen`
with explicit mode, concurrency, seed and GPU. Keep these receipts under
`screen/`.

To run a single Synthetic screen, use a fresh output directory and two
free ports. The installed runtime interpreter must be available in the
current shell.

```bash
PROFILE=artifacts/cdlm/aiperf/synthetic-screen
python -B scripts/cdlm/benchmark_aiperf.py prepare --output "$PROFILE" --repeats 17
python -B scripts/cdlm/benchmark_aiperf.py run --output "$PROFILE" \
  --client "$CDLM_AIPERF_CLIENT" --screen --modes C8 --concurrency 1 \
  --repeats 17 --gpu "$CDLM_GPU" --port 33080 --upstream-port 33081
```

Client concurrency is the number of outstanding client requests. Maximum
batch size limits server execution group size. A throughput speedup divides
native output tok/s by HF output tok/s. A latency speedup divides HF mean
client E2E latency by native mean client E2E latency.

## Published Diffusion-Only results

The accepted six-lane campaign used Sigma-3B Instruct at the pinned revision,
DDIM-8 and BF16 on A100 80 GB. Each profile ran on one GPU. Native modes
used Triton. Synthetic used fixed 256-token inputs and outputs. ShareGPT
used natural EOS with a 512-token cap. The sweep covered five modes at
concurrency 1, 2, 4, 8, 16 and 32 with seeds 17, 18 and 19.

| Workload at concurrency 32 | C8 output tokens/s | C8 mean E2E latency (s) | C8 / HF8 throughput |
| --- | ---: | ---: | ---: |
| Synthetic | 887.65 | 8.79 | 1.76× |
| ShareGPT | 726.61 | 7.32 | 3.20× |

| Measured speedup | Synthetic | ShareGPT |
| --- | ---: | ---: |
| Single-request E2E latency, HF1 / I1 at C=1 | 4.70× | 4.20× |
| Output throughput, C8 Combined / HF8 static HF at C=32 | 1.76× | 3.20× |
| Output throughput, C8 continuous / I8 native static at C=32 | 1.12× | 1.34× |
| Mean E2E latency, I8 native static / C8 continuous at C=32 | 1.07× | 1.65× |

For ShareGPT, the two measured operating points below have comparable mean
E2E latency at different client concurrency levels. Their throughput ratio
is 726.61 / 220.96 ≈ **3.29×**.

| Configuration | Client concurrency | Output tokens/s | Mean E2E latency (s) |
| --- | ---: | ---: | ---: |
| HF-8 | 8 | 220.96 | 7.68 |
| Combined | 32 | 726.61 | 7.32 |

![Synthetic throughput versus concurrency](../../assets/cdlm/synthetic/throughput-vs-concurrency.png)
![ShareGPT latency versus concurrency](../../assets/cdlm/sharegpt/latency-vs-concurrency.png)

| Workload | Throughput | Latency | Throughput vs. request speed | Aggregate numbers |
| --- | --- | --- | --- | --- |
| Synthetic | [PDF](../../assets/cdlm/synthetic/throughput-vs-concurrency.pdf) | [PDF](../../assets/cdlm/synthetic/latency-vs-concurrency.pdf) | [PDF](../../assets/cdlm/synthetic/throughput-vs-request-speed.pdf) | [CSV](../../assets/cdlm/synthetic/summary.csv) |
| ShareGPT | [PDF](../../assets/cdlm/sharegpt/throughput-vs-concurrency.pdf) | [PDF](../../assets/cdlm/sharegpt/latency-vs-concurrency.pdf) | [PDF](../../assets/cdlm/sharegpt/throughput-vs-request-speed.pdf) | [CSV](../../assets/cdlm/sharegpt/summary.csv) |

Throughput is returned output tokens divided by the measured wall-clock
interval. E2E latency is measured at the client. Each cell is a mean over three
profiles. ShareGPT output lengths vary across modes. Different concurrency
levels ran on different devices of the same GPU model, so comparisons across
concurrency can include device-specific variation.
ShareGPT retained per-profile process samples. Synthetic process monitoring
was incomplete. The measurements support engineering comparisons under
these conditions. Statistical equivalence was outside the scope of the campaign.




## Self-Speculative benchmark conditions

The reported Synthetic and ShareGPT throughput ratios are 9.33× and 9.84×.
The supplied release protocol specifies the pinned distilled checkpoint,
one NVIDIA H200, BF16, client concurrency 32, HF batch size 1, SGLang
maximum batch size 4, 64 timed requests per workload and backend, and seed 17.
These ratios include differences in batching and serving execution.

Use the [model guide](../../docs/cdlm-models.md#self-speculative-decoding)
for native draft and verification configuration. The Diffusion-Only AIPerf
driver above uses the Instruct checkpoint and DDIM-8. The driver, workload
receipts, exact generation and stopping settings, and repeat-level results
for the two Self-Speculative ratios are unavailable in this checkout.
The supplied conditions and ratios are reported here as published figures.

## Standalone evaluation

Use the verified runtime and matching checkout. This workflow uses a separate
scoring environment, an assigned idle A100, and the pinned Instruct model.
You can follow it without installing AIPerf or downloading ShareGPT.

### Step 1 — Prepare the evaluation environment

GSM8K, MATH-500 and IFEval use `scripts/cdlm/run_evaluation.sh` for
preparation, inference, scoring, aggregation and resume. Evaluation has no
AIPerf dependency. Fixed-checkpoint runs verify the served model path when
given `--model-path` and run with the optional version guard unset. An
explicitly supplied version retains the existing isolation checks.

Use JSONL inputs in the following locations relative to `EVAL_DATA`.
Preserve the original split order and fields when converting Parquet to JSONL.

- `gsm8k/train.jsonl` and `gsm8k/test.jsonl`
- `math500/test.jsonl`
- `ifeval/train.jsonl`

The pinned dataset inputs are `openai/gsm8k@740312add88f781978c0658806c59bc2815b9866`,
`HuggingFaceH4/MATH-500@6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be` and
`google/IFEval@966cd89545d6b6acfd7638bc708b98261ca58e84`. Place their files in the layout above.

Set `IFEVAL_SOURCE` to the `instruction_following_eval` directory of Google
Research revision `448da0198aafe6b14acac070a170fcc31a61767c`.
Set `SIGMA_IFEVAL_NLTK_DATA` to a directory containing the offline
`tokenizers/punkt` and `tokenizers/punkt_tab`. Preparation uses Transformers,
PyArrow and Math-Verify. The validated preparation versions were Transformers
5.24.1, PyArrow 26.0.1 and Math-Verify 0.9.0. Scoring uses Math-Verify and the checker dependencies,
including NLTK and langdetect. See `requirements-evaluation.txt` for the validated
scoring pins. To provision the standalone evaluator, set `EVAL_PYTHON`
to a Python interpreter in a separate environment. The model and Hugging Face
CLI come from the installed runtime. Evaluation does not require the benchmark
client environment or the ShareGPT input.

```bash
cd "$CDLM_SOURCE"
conda activate "$CDLM_WORK/runtime"
conda create --prefix "$CDLM_WORK/evaluation" python=3.12 pip -y
export EVAL_PYTHON="$CDLM_WORK/evaluation/bin/python"
"$EVAL_PYTHON" -m pip install transformers==5.24.1 pyarrow==26.0.1 \
  -r scripts/cdlm/requirements-evaluation.txt
```

### Step 2 — Download and verify evaluation inputs

To assemble the portable inputs, choose writable directories for
`EVAL_DATA`, `IFEVAL_SOURCE`, and `SIGMA_IFEVAL_NLTK_DATA`. Run once
with network access before offline evaluation.

```bash
export EVAL_DATA="$PWD/artifacts/cdlm/evaluation-inputs"
export IFEVAL_SOURCE="$EVAL_DATA/instruction_following_eval"
export SIGMA_IFEVAL_NLTK_DATA="$EVAL_DATA/nltk"
mkdir -p "$EVAL_DATA"/{gsm8k,math500,ifeval} "$IFEVAL_SOURCE" "$SIGMA_IFEVAL_NLTK_DATA"
gsm_train="$(hf download openai/gsm8k main/train-00000-of-00001.parquet \
  --repo-type dataset --revision 740312add88f781978c0658806c59bc2815b9866 --quiet)"
gsm_test="$(hf download openai/gsm8k main/test-00000-of-00001.parquet \
  --repo-type dataset --revision 740312add88f781978c0658806c59bc2815b9866 --quiet)"
"$EVAL_PYTHON" - "$gsm_train" "$gsm_test" "$EVAL_DATA/gsm8k" <<'PYTHON'
import json
import sys
from pathlib import Path
from pyarrow.parquet import read_table

train, test, destination = map(Path, sys.argv[1:])
for split, source in (("train", train), ("test", test)):
    rows = read_table(source).to_pylist()
    with (destination / f"{split}.jsonl").open("w", encoding="utf-8") as output:
        for row in rows:
            output.write(json.dumps(row, ensure_ascii=False) + "\n")
PYTHON
curl -fsSL https://huggingface.co/datasets/HuggingFaceH4/MATH-500/resolve/6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be/test.jsonl \
  -o "$EVAL_DATA/math500/test.jsonl"
curl -fsSL https://huggingface.co/datasets/google/IFEval/resolve/966cd89545d6b6acfd7638bc708b98261ca58e84/ifeval_input_data.jsonl \
  -o "$EVAL_DATA/ifeval/train.jsonl"
scorer_url=https://raw.githubusercontent.com/google-research/google-research/448da0198aafe6b14acac070a170fcc31a61767c
for file in evaluation_lib.py instructions_registry.py instructions.py instructions_util.py; do
  curl -fsSL "$scorer_url/instruction_following_eval/$file" -o "$IFEVAL_SOURCE/$file"
done
curl -fsSL "$scorer_url/LICENSE" -o "$IFEVAL_SOURCE/LICENSE"
"$EVAL_PYTHON" -m nltk.downloader -d "$SIGMA_IFEVAL_NLTK_DATA" punkt punkt_tab
NLTK_DATA="$SIGMA_IFEVAL_NLTK_DATA" "$EVAL_PYTHON" -c \
  'import nltk; nltk.data.find("tokenizers/punkt"); nltk.data.find("tokenizers/punkt_tab"); nltk.sent_tokenize("First sentence. Second sentence.")'
(
  cd "$SIGMA_IFEVAL_NLTK_DATA" || exit
  sha256sum --check <<'SHA256'
dda37972ae88998a6fd3e3ec002697a6bd362b32d050fda7d7ca5276873092aa  tokenizers/punkt/english.pickle
92a3e070f43d9b4c5534758ca40ad7343b04e7e29bfe0c2eb658a39445a4f779  tokenizers/punkt_tab/english/abbrev_types.txt
8e2da1225e4dd2cc9dba261ee231ccb134859e21b46006e7f472c5ee269af0cf  tokenizers/punkt_tab/english/collocations.tab
4bbcca25ed3d3f06c02402abf8419b9f033b8adc06e7b482eca4e45f81a5dc4c  tokenizers/punkt_tab/english/ortho_context.tab
f3f8535483e1dba487241b764945168123bca3209a9645e59acd1225dc76edac  tokenizers/punkt_tab/english/sent_starters.txt
SHA256
)
for dataset_file in "$EVAL_DATA"/{gsm8k/train,gsm8k/test,math500/test,ifeval/train}.jsonl; do
  awk 'END { print FILENAME, NR }' "$dataset_file"
done
```

The checksum block verifies the English resources used for the reference setup.
The JSONL counts should be 7,473, 1,319, 500 and 541, respectively.
Keep these dependencies away from the inference
runtime. Use an evaluation Python environment with the preparation and scoring
dependencies listed above. Use the SGLang runtime for native serving. The
historical profile additionally requires the original frozen
prompt and scorer receipts. The normal-EOS profile prepares fresh receipts.

### Step 3 — Prepare the manifest and launch the server

In Terminal 1, download the pinned checkpoint, choose your assigned GPU
and prepare the manifest before launching the server. Wait for readiness.

```bash
export CDLM_MODEL="$(hf download nvidia/Nemotron-Labs-Sigma-3B-instruct \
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

Prepare the manifest in Terminal 1.

```bash
export SIGMA_TARGET_PYTHON="$CDLM_WORK/runtime/bin/python"
CDLM_PYTHON="$EVAL_PYTHON" scripts/cdlm/run_evaluation.sh prepare \
  --manifest-id sigma-normal-eos --profile examples/cdlm/normal_eos_ddim32.json \
  --model-path "$CDLM_MODEL" --data-root "$EVAL_DATA" --ifeval-source "$IFEVAL_SOURCE"

```

After preparation succeeds, launch the evaluation server in Terminal 1.

```bash
[[ "${CDLM_GPU:-}" =~ ^([0-9]+|GPU-[[:xdigit:]-]+)$ ]] &&
SIGMA_DLLM_CONFIG="$PWD/examples/cdlm/native_reference_ddim32.yaml" \
SIGMA_CONTEXT_LENGTH=8192 \
SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION=0 \
  bash scripts/cdlm/launch_server.sh "$CDLM_GPU" I1 33600 "$CDLM_MODEL"

```

### Step 4 — Generate, score and summarize in Terminal 2

Restore `CDLM_SOURCE` and `CDLM_WORK` using the absolute installation paths.
Start with the smoke subset. After a successful summary, you may run
`full` with a new run ID for the full split. Use that run ID for every
subsequent scoring, summary and resume command.

```bash
cd "$CDLM_SOURCE"
conda activate "$CDLM_WORK/runtime"
EVAL_PYTHON="$CDLM_WORK/evaluation/bin/python"
IFEVAL_SOURCE="$PWD/artifacts/cdlm/evaluation-inputs/instruction_following_eval"
export SIGMA_IFEVAL_NLTK_DATA="$PWD/artifacts/cdlm/evaluation-inputs/nltk"
CDLM_MODEL="$(hf download nvidia/Nemotron-Labs-Sigma-3B-instruct \
  --revision 057a0843f4979c1f8ef0182b194dd1133e85b764 --quiet)"
scripts/cdlm/run_evaluation.sh smoke --run-id sigma-eval-smoke --manifest-id sigma-normal-eos \
  --backend sglang --variant reference --concurrency 1 --model-path "$CDLM_MODEL" \
  --endpoints http://127.0.0.1:33600

CDLM_PYTHON="$EVAL_PYTHON" scripts/cdlm/run_evaluation.sh score \
  --run-id sigma-eval-smoke --score-revision pinned-v1 --ifeval-source "$IFEVAL_SOURCE"
scripts/cdlm/run_evaluation.sh summary --run-id sigma-eval-smoke \
  --score-revision pinned-v1 --require-complete
```

### Step 5 — Resume if needed and stop the server

Resume an interrupted native evaluation with the same run ID, checkpoint and
endpoint. Committed generations are reused.

```bash
scripts/cdlm/run_evaluation.sh resume --run-id sigma-eval-smoke \
  --model-path "$CDLM_MODEL" --endpoints http://127.0.0.1:33600
```

Evaluation writes its run data and reports under
`artifacts/cdlm/evaluation/`. Confirm the summary succeeds with
`--require-complete`. After scoring and a complete summary, stop the inference server in
Terminal 1 with Ctrl+C. Keep the run artifacts to resume or audit it.

### Historical compatibility profile

`examples/cdlm/historical_ddim32.json` is reserved for reproducing the
archived fixed-budget protocol with its original hashed prompt, plan and scoring
receipts. Those receipts are outside the public distribution. Use
`examples/cdlm/normal_eos_ddim32.json` for the standalone workflow above.
