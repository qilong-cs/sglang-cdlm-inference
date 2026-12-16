# Install native Sigma inference

The recommended workflow installs a prebuilt wheel in a new Conda
environment and verifies one native request. Start in Bash with network
access. An assigned GPU is needed for the CUDA check and inference smoke.

## Step 1 — Check system requirements

```bash
nvidia-smi
git --version
conda --version
```

Validation covered Linux x86-64, CPython 3.12.16, A100 80 GB, BF16,
CUDA 13.4 PyTorch and NVIDIA driver 615.71.09. Use a compatible driver.
Resolve missing tools or GPU access before continuing. Git is needed for
the clone workflow. With a source archive you can skip the Git check.

## Step 2 — Clone the matching release

Choose a compatible tag from [GitHub Releases](https://github.com/qilong-cs/sglang-cdlm-inference/releases).
Replace `YOUR_RELEASE_TAG` with that exact tag. Run from your home directory.

```bash
export CDLM_RELEASE='YOUR_RELEASE_TAG'
```

After setting the exact tag, clone its source from your home directory.

```bash
cd "$HOME"
git clone --branch "$CDLM_RELEASE" --single-branch \
  https://github.com/qilong-cs/sglang-cdlm-inference.git
cd sglang-cdlm-inference
export CDLM_SOURCE="$PWD"
export CDLM_WORK="$HOME/cdlm-work/$CDLM_RELEASE"
mkdir -p "$CDLM_WORK/assets"
ls examples/cdlm
```

Alternatively, extract the same release's **Source code** archive, enter
its root and run the commands from `export CDLM_SOURCE` onward with the
selected `CDLM_RELEASE` set. The listing should include `ddim8.yaml` and
`sigma_3b_self_spec.yaml`. Record the two absolute paths below for a new
terminal.

```bash
printf 'Source: %s\nWork: %s\n' "$CDLM_SOURCE" "$CDLM_WORK"
```

## Step 3 — Download release assets

On the same release page, download a compatible prebuilt SGLang CDLM wheel,
`SHA256SUMS`, and `runtime-constraints.txt` from **Assets**. Save them together
in a fresh directory. For the runtime below, choose a wheel tagged for
CPython 3.12 and Linux x86-64. Keep the source archive and all three assets
from the same release.

Save all three files to **`$CDLM_WORK/assets`**, the directory created
in Step 2 under `$HOME/cdlm-work/<tag>/assets/`. The checkout also has
an `assets/` directory for project figures. If the browser saved the
release files under `sglang-cdlm-inference/assets/` or in Downloads,
move or copy just those three downloaded files to the directory printed
below before proceeding.

```bash
export CDLM_ASSETS="$CDLM_WORK/assets"
printf 'Release asset directory: %s\n' "$CDLM_ASSETS"
ls -1 "$CDLM_ASSETS"
```

Confirm the listing contains your `.whl`, `SHA256SUMS`, and
`runtime-constraints.txt` side by side.

Alternatively, use the GitHub CLI to download the assets for the tag you
selected in Step 2.

```bash
export CDLM_ASSETS="$CDLM_WORK/assets"
mkdir -p "$CDLM_ASSETS"
gh release download "$CDLM_RELEASE" --repo qilong-cs/sglang-cdlm-inference \
  --dir "$CDLM_ASSETS" --pattern '*.whl' --pattern SHA256SUMS \
  --pattern runtime-constraints.txt
```

## Step 4 — Create the Python environment

Create one clean environment outside the source tree. The following pins
match the validated CUDA 13.4 runtime.

```bash
conda create --prefix "$CDLM_WORK/runtime" python=3.12.16 pip -y
conda activate "$CDLM_WORK/runtime"
unset PYTHONPATH
python --version
```

Expect Python 3.12.16. In a new terminal, restore the recorded absolute
paths for `CDLM_SOURCE` and `CDLM_WORK`, then repeat the activation command.

## Step 5 — Install PyTorch

Run this in the activated runtime.

```bash
python -I -m pip install --index-url https://download.pytorch.org/whl/cu134 \
  'torch==2.15.0' 'torchaudio==2.11.1' 'torchvision==0.29.2'
```

After installation, confirm the CUDA build and GPU visibility.

```bash
python -I -c 'import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())'
```

Expect `2.15.0+cu134`, `13.4` and `True` on the assigned GPU. If CUDA is
unavailable, consult Troubleshooting before continuing.

## Step 6 — Install SGLang CDLM

### 6a. Find the wheel

Run this block first. If you see `No such file or directory`, go back to
Step 3 and check where your browser saved the three release assets.

```bash
export CDLM_ASSETS="$CDLM_WORK/assets"
ls -- "$CDLM_ASSETS"/*.whl
```

### 6b. Set the wheel filename

Copy the filename from the listing, including `.whl` and excluding the
directory path. **Replace the entire placeholder inside the quotes before
running this block.** If several wheels are listed, choose the compatible
CPython 3.12 Linux x86-64 wheel for this workflow.

```bash
CDLM_WHEEL_NAME='REPLACE_WITH_THE_SELECTED_WHEEL_FILENAME.whl'
```

### 6c. Verify and install

Run this block after setting the actual filename. The install starts only
if exactly one matching checksum entry verifies successfully.

```bash
(
  set -euo pipefail
  [[ "$CDLM_ASSETS" == /* ]]
  [[ "$CDLM_WHEEL_NAME" == *.whl && "$CDLM_WHEEL_NAME" != */* ]]
  cd "$CDLM_ASSETS"
  test -f "$CDLM_WHEEL_NAME"
  test -f runtime-constraints.txt
  awk -v wheel="$CDLM_WHEEL_NAME" '
    $2 == wheel || $2 == "./" wheel || $2 == "*" wheel || $2 == "*./" wheel {
      print
      matches++
    }
    END { if (matches != 1) exit 1 }
  ' SHA256SUMS | sha256sum --check --strict
  "$CDLM_WORK/runtime/bin/python" -I -m pip install \
    -c "$CDLM_ASSETS/runtime-constraints.txt" "$CDLM_ASSETS/$CDLM_WHEEL_NAME"
)
```

Run `python -I -m pip check` in the runtime. Continue to Step 7 only after
the checksum, install and dependency checks pass. The release constraints reproduce the
validated dependency versions. Unconstrained dependency resolution has not
been verified.

## Step 7 — Verify the installation

### Terminal 1 — Restore the environment and verify the install

Terminal 1 is the shell that runs the server. If you are still in the
shell from Step 6, keep its existing `CDLM_SOURCE` and `CDLM_WORK`.
If you opened a new shell, replace both placeholders with the absolute
paths printed in Step 2 and run this block first.

```bash
export CDLM_SOURCE='/replace/with/the/extracted/or/cloned/source/root'
export CDLM_WORK='/replace/with/your/cdlm-work/release-directory'
```

These are the only paths you need to restore. This step sets `CDLM_MODEL`
and `CDLM_GPU` below. The release tag, asset directory, and wheel filename
are needed only for installation. In either Terminal 1 session, activate
the installed runtime and check that `sglang.__file__` is in that
environment's `site-packages`.

```bash
conda activate "$CDLM_WORK/runtime"
unset PYTHONPATH
mkdir -p "$CDLM_WORK/smoke"
cd "$CDLM_WORK/smoke"
python -I -m pip check
python -I -c 'import sglang, sys; from pathlib import Path; p = Path(sglang.__file__).resolve(); assert p.is_relative_to(Path(sys.prefix).resolve()), p; print(p)'
sglang --help
python -I -m sglang.launch_server --help
```

### Terminal 1 — Download the model and select a GPU

Download the pinned Instruct snapshot, then list the visible GPUs.

```bash
export CDLM_MODEL="$(hf download nvidia/Nemotron-Labs-Sigma-3B-instruct \
  --revision 057a0843f4979c1f8ef0182b194dd1133e85b764 --quiet)"
test -f "$CDLM_MODEL/config.json"
```

List the GPUs in a separate block.

```bash
nvidia-smi -L
```

Choose one idle A100 assigned to you. **Replace `YOUR_ASSIGNED_GPU` with
that GPU's index or `GPU-…` UUID before running this block.**

```bash
export CDLM_GPU='YOUR_ASSIGNED_GPU'
```

### Terminal 1 — Start the server

Make sure port 33830 is free. Leave Terminal 1 open while the server runs.

```bash
[[ "${CDLM_GPU:-}" =~ ^([0-9]+|GPU-[[:xdigit:]-]+)$ ]] &&
test -f "$CDLM_MODEL/config.json" &&
env -u PYTHONPATH CUDA_VISIBLE_DEVICES="$CDLM_GPU" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  python -I -m sglang.launch_server --model-path "$CDLM_MODEL" --trust-remote-code \
  --dtype bfloat16 --attention-backend triton --dllm-algorithm SigmaDiffusion \
  --dllm-algorithm-config "$CDLM_SOURCE/examples/cdlm/ddim8.yaml" \
  --host 127.0.0.1 --port 33830 --context-length 2048 \
  --max-running-requests 1 --max-total-tokens 32768 --skip-server-warmup
```

### Terminal 2 — Check readiness and send the smoke request

Start a second shell on the **same machine**. Terminal 2 needs curl.
It needs no Conda activation or `CDLM_*` variables because the request
uses the fixed local address and port.

Allow about a minute for checkpoint loading and server startup on the
validated A100. A first launch can take longer. Run the readiness check
below. Expect HTTP `200`. If the connection is refused while Terminal 1
is still loading, wait and retry. If the server exits, inspect the error
in Terminal 1 before continuing.

```bash
curl --fail --silent --show-error --output /dev/null \
  --write-out 'HTTP %{http_code}\n' http://127.0.0.1:33830/health
```

Once the readiness check succeeds, send the smoke request.

```bash
curl --fail-with-body http://127.0.0.1:33830/generate \
  -H 'Content-Type: application/json' \
  -d '{"rid":"install-smoke","input_ids":[1000,1000,1000],"sampling_params":{"sampling_seed":17,"max_new_tokens":64,"ignore_eos":true,"temperature":0}}'
```

Check for 64 integer values in `output_ids`, `meta_info.id` equal to
`install-smoke`, `meta_info.seed` equal to 17, and a length finish reason.
This smoke uses three repeated token IDs and disables EOS stopping. The
response text can look repetitive or garbled. Judge installation success
by the HTTP response and fields above. Stop the server with Ctrl+C in
Terminal 1 and check that the port and GPU are released.

## Installation complete

Return to the [README Getting Started guide](../README.md#getting-started)
for the Base text completion and Instruct chat examples, followed by the
[Self-Speculative solar panel chat example](cdlm-models.md#self-speculative-decoding).

## Optional — Build from source

Use a source release containing both `python/` and `rust/`, including
`rust/Cargo.lock`. Use Rust and Cargo 1.92, a C++20 compiler, and a working
CMake installation. CMake builds the bundled libjpeg-turbo. NASM is optional
and enables assembly acceleration for that library.

Set `CDLM_SOURCE` and `CDLM_WORK` from the extracted source root using the
path setup in Step 2. Follow Steps 4 and 5 to create the runtime and
install the CUDA PyTorch stack. Then create a separate build environment.

```bash
cd "$CDLM_SOURCE"
mkdir -p "$CDLM_WORK/dist"
conda create --prefix "$CDLM_WORK/build" python=3.12.16 pip -y

export CARGO_HOME="$CDLM_WORK/cargo"
export RUSTUP_HOME="$CDLM_WORK/rustup"
curl --proto '=https' --tlsv1.2 -fsSL https://sh.rustup.rs -o "$CDLM_WORK/rustup-init.sh"
sh "$CDLM_WORK/rustup-init.sh" -y --no-modify-path --profile minimal --default-toolchain none
export PATH="$CDLM_WORK/build/bin:$CARGO_HOME/bin:$PATH"
rustup toolchain install 1.92 --profile minimal --component clippy,rustfmt
export RUSTUP_TOOLCHAIN=1.92
export CARGO_TARGET_DIR="$CDLM_WORK/rust-target"

"$CDLM_WORK/build/bin/python" -m pip install \
  build 'setuptools>=61.0' 'setuptools-rust>=1.11' 'setuptools-scm>=8.0' wheel
"$CDLM_WORK/build/bin/python" -m pip install \
  --index-url https://download.pytorch.org/whl/cu134 \
  'torch==2.15.0' 'torchaudio==2.11.1' 'torchvision==0.29.2'
```

Run the upstream wheel build with the local validation version below or
the version assigned to your source release. If the archive carries
`README.md` and `LICENSE` only at the root, stage them for Python
metadata and remove those copies on exit.

```bash
(
  set -e
  cd "$CDLM_SOURCE"
  staged=()
  trap 'if (( ${#staged[@]} )); then rm -f -- "${staged[@]}"; fi' EXIT
  for file in README.md LICENSE; do
    if [[ ! -e "python/$file" && ! -L "python/$file" ]]; then
      staged+=("python/$file")
      cp -- "$file" "python/$file"
    fi
  done
  export SETUPTOOLS_SCM_PRETEND_VERSION_FOR_SGLANG=0.0.0+cdlm.local
  "$CDLM_WORK/build/bin/python" -m build --wheel --no-isolation --outdir "$CDLM_WORK/dist" python
)
```

The verified build used CMake 4.3.4 and GCC/G++ 13.3. Set `CMAKE` to the
absolute path of an existing CMake executable if it is outside PATH.

Set `CDLM_WHEEL` to the absolute path of the wheel just built, then install it.
Use the matching release constraints when reproducing the validated stack.

```bash
read -rp 'Absolute path to the newly built wheel: ' CDLM_WHEEL
"$CDLM_WORK/runtime/bin/python" -I -m pip install "$CDLM_WHEEL"
```

For source development in a compatible environment, `PYTHONPATH="$PWD/python"`
selects checkout modules. The
[benchmark launcher](../scripts/cdlm/launch_server.sh) also selects checkout
modules. Use the direct module launch below for installed wheel validation.

After installation, return to [Step 7](#step-7--verify-the-installation).

## Troubleshooting

### Runtime installation

- If a model path contains `Downloaded` or `path:`, rerun `hf download`
  with `--quiet` and check that the returned directory contains `config.json`.
- If wheel installation fails, verify the checksum, Python version,
  architecture, CUDA PyTorch pins and matching constraints. Check that the
  environment has room for the dependencies and both model snapshots.
- If CUDA is unavailable, check `nvidia-smi` and the runtime interpreter.

```bash
"$CDLM_WORK/runtime/bin/python" -I -c 'import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())'
```

### Source build

- Check Cargo, the C++ compiler and CMake before building. If CMake lives
  outside PATH, set `CMAKE` to its absolute executable path and check
  `"$CMAKE" --version` in the build shell. It needs access to its own
  shared libraries.
- Keep the explicit SCM version for source archives without Git metadata.
  Reserve disk space for the Rust target directory and build environment.
