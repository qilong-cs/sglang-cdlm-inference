"""Prepare, run and report the Sigma DDIM-8 AIPerf benchmark."""

import argparse
import csv
import fcntl
import hashlib
import json
import os
import random
import shutil
import signal
import socket
import statistics
import subprocess
import sys
import time
import uuid
from collections import Counter
from contextlib import ExitStack
from pathlib import Path

from aiperf_sharegpt import distribution
from aiperf_sharegpt import prepare as prepare_sharegpt
from benchmark_helpers import percentile, request_json

ROOT = Path(__file__).resolve().parents[2]
MODES = ("HF1", "I1", "HF8", "I8", "C8")
CONCURRENCY = (1, 2, 4, 8, 16, 32)
REPEATS = (17, 18, 19)
STATIC_COALESCING_MS = 25
REVISION = "057a0843f4979c1f8ef0182b194dd1133e85b764"


def write(path, value):
    with path.open("x") as handle:
        json.dump(value, handle, indent=2, allow_nan=False)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def manifest(model, isl, osl, seed):
    if isl < 1 or osl < 32 or osl % 32 or isl + osl + 2 > 2048:
        raise ValueError(
            "Geometry must fit context 2048 with two reserved tokens and complete output blocks"
        )
    tokenizer = json.loads((model / "tokenizer.json").read_text())
    vocabulary = tokenizer["model"]["vocab"]
    if isinstance(vocabulary, dict):
        vocabulary = vocabulary.items()
    else:
        vocabulary = ((item[0], index) for index, item in enumerate(vocabulary))
    excluded = {row["id"] for row in tokenizer.get("added_tokens", [])}
    pool = sorted(
        index
        for token, index in vocabulary
        if index not in excluded
        and token.removeprefix("▁").removeprefix("Ġ").isascii()
        and token.removeprefix("▁").removeprefix("Ġ").isalpha()
    )
    rng = random.Random(seed)
    prefixes = rng.sample(pool, 576)
    seeds = rng.sample(range(1, 2**31), 576)
    return [
        {
            "input_ids": [prefix] + rng.choices(pool, k=isl - 1),
            "sampling_params": {
                "temperature": 0,
                "ignore_eos": True,
                "sampling_seed": seeds[i],
                "max_new_tokens": osl,
            },
            "stream": False,
        }
        for i, prefix in enumerate(prefixes)
    ]


def tokenizer_and_stops(model):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        model, trust_remote_code=True, local_files_only=True
    )
    eos = {tokenizer.eos_token_id}
    for file in ("config.json", "generation_config.json"):
        value = json.loads((model / file).read_text()).get("eos_token_id")
        eos.update(value if isinstance(value, list) else [value])
    added = tokenizer.get_added_vocab()
    eos.update(
        added[k]
        for k in ("<|eom_id|>", "<|content_model_end_sampling|>", "<|ifm|im_end|>")
        if k in added
    )
    eos.discard(None)
    return tokenizer, eos


def replay(rows, prefix):
    return {
        "data": [
            {
                "session_id": f"slot-{i:06}",
                "payloads": [dict(row, rid=f"{prefix}-slot-{i:06}")],
            }
            for i, row in enumerate(rows)
        ]
    }


def client_command(args, path, output, concurrency, count, tokenizer=None):
    return [
        args.client,
        "profile",
        "--model",
        "Sigma-3B-Instruct",
        "--tokenizer",
        str(tokenizer or args.model),
        "--url",
        f"http://127.0.0.1:{args.port}",
        "--endpoint",
        "/generate",
        "--endpoint-type",
        "template",
        "--extra-inputs",
        'payload_template:{"text":{{ text | tojson }}}',
        "--extra-inputs",
        "response_field:text",
        "--input-file",
        str(path),
        "--custom-dataset-type",
        "inputs_json",
        "--dataset-sampling-strategy",
        "sequential",
        "--random-seed",
        "17",
        "--concurrency",
        str(concurrency),
        "--request-count",
        str(count),
        "--wait-for-model-timeout",
        "0",
        "--request-timeout-seconds",
        str(args.timeout),
        "--artifact-dir",
        str(output),
        "--export-level",
        "raw",
        "--no-server-metrics",
        "--no-gpu-telemetry",
        "--no-auto-plot",
    ]


def source_hashes():
    paths = (
        "scripts/cdlm/aiperf_sharegpt.py",
        "scripts/cdlm/benchmark_aiperf.py",
        "scripts/cdlm/aiperf_benchmark_endpoint.py",
        "scripts/cdlm/hf_reference.py",
        "scripts/cdlm/benchmark_helpers.py",
        "scripts/cdlm/launch_server.sh",
        "examples/cdlm/ddim8.yaml",
        "python/sglang/srt/dllm/algorithm/sigma.py",
        "python/sglang/srt/dllm/mixin/scheduler.py",
        "python/sglang/srt/models/nemotron_labs_sigma.py",
        "python/sglang/srt/models/sigma_optimizations.py",
    )
    return {
        path: hashlib.sha256((ROOT / path).read_bytes()).hexdigest() for path in paths
    }


def records(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def normalize(replay_data, ingress, client, concurrency):
    expected = {s["payloads"][0]["rid"]: s["payloads"][0] for s in replay_data["data"]}
    if len(client) != len(expected) or len(ingress) != len(expected):
        raise ValueError("Client or ingress count mismatch")
    seen = set()
    by_client = {}
    tokens = 0
    lengths = []
    input_lengths = []
    finishes = Counter()
    cap_hits = 0
    for row in ingress:
        rid = row["rid"]
        if "error" in row or rid in seen or row["payload"] != expected[rid]:
            raise ValueError("Ingress error, duplicate or replay mutation")
        seen.add(rid)
        identity = row["client_id"]
        if not identity or identity in by_client:
            raise ValueError("Missing or duplicate client request identity")
        by_client[identity] = row
        response = row["response"]
        length = len(
            response.get("output_ids", response["meta_info"].get("output_token_ids"))
        )
        lengths.append(length)
        input_lengths.append(len(row["payload"]["input_ids"]))
        tokens += length
        finishes[
            response["meta_info"].get("finish_reason", {}).get("type", "unknown")
        ] += 1
        cap_hits += length == row["payload"].get("sampling_params", {}).get(
            "max_new_tokens"
        )
    events, latencies, client_ids = [], [], set()
    per_request_tps = []
    for row in client:
        meta = row["metadata"]
        identity = meta["x_request_id"]
        if identity not in by_client or identity in client_ids or row.get("error"):
            raise ValueError(
                "Client record does not match a successful ingress request"
            )
        client_ids.add(identity)
        start, end = meta["request_start_ns"], meta["request_end_ns"]
        if end <= start:
            raise ValueError("Invalid client interval")
        latencies.append((end - start) / 1e9)
        response = by_client[identity]["response"]
        per_request_tps.append(
            len(
                response.get(
                    "output_ids", response["meta_info"].get("output_token_ids")
                )
            )
            / latencies[-1]
        )
        events.extend([(start, 1), (end, -1)])
    if not events:
        raise ValueError("No measured requests")
    active = peak = area = 0
    events.sort()
    previous = events[0][0]
    for timestamp, change in events:
        area += active * (timestamp - previous)
        active += change
        peak = max(peak, active)
        previous = timestamp
    if peak > concurrency:
        raise ValueError("Observed HTTP concurrency exceeds limit")
    span = events[-1][0] - events[0][0]
    duration = span / 1e9
    return dict(
        requests=len(client),
        tokens=tokens,
        duration_seconds=duration,
        output_tokens_per_second=tokens / duration,
        requests_per_second=len(client) / duration,
        peak_concurrency=peak,
        mean_concurrency=area / span,
        mean_latency=statistics.mean(latencies),
        mean_individual_request_tps=statistics.mean(per_request_tps),
        output_length_histogram=dict(Counter(lengths)),
        finish_reasons=dict(finishes),
        cap_hits=cap_hits,
        completion_rate=len(client) / len(expected),
        input_length=distribution(input_lengths),
        output_length=distribution(lengths),
        individual_request_tps=distribution(per_request_tps),
        latency_weighted_request_tps=tokens / sum(latencies),
        cap_hit_fraction=cap_hits / len(expected),
        empty_responses=lengths.count(0),
        failed_requests=0,
        generation_only_tps=None,
        **{f"p{p}_latency": percentile(latencies, p / 100) for p in (50, 90, 95, 99)},
    )


def stop(process):
    if process.poll() is None:
        os.killpg(process.pid, signal.SIGTERM)
        try:
            process.wait(timeout=15)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()


def launch(stack, command, log, env):
    handle = stack.enter_context(log.open("x"))
    process = subprocess.Popen(
        command,
        stdout=handle,
        stderr=subprocess.STDOUT,
        env=env,
        cwd=ROOT,
        start_new_session=True,
    )
    stack.callback(stop, process)
    return process


def ready(process, port):
    deadline = time.monotonic() + 600
    while time.monotonic() < deadline and process.poll() is None:
        try:
            request_json(f"http://127.0.0.1:{port}/health", timeout=2)
            return
        except OSError:
            time.sleep(1)
    raise RuntimeError(f"Server on {port} failed readiness; inspect its log")


def gpu_check(gpu):
    inventory = (
        subprocess.check_output(
            [
                "nvidia-smi",
                "-i",
                gpu,
                "--query-gpu=uuid,name,memory.total,memory.free",
                "--format=csv,noheader,nounits",
            ],
            text=True,
        )
        .strip()
        .split(", ")
    )
    gpu_uuid, name, total, free = inventory
    busy = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid", "--format=csv,noheader"],
        text=True,
    ).splitlines()
    if (
        "A100" not in name
        or int(total) < 80000
        or int(free) < 76000
        or gpu_uuid in busy
    ):
        raise RuntimeError(f"GPU {gpu} is not an available A100 80GB")
    return inventory


def execution(folder, mode, rids, concurrency):
    if mode.startswith("HF"):
        evidence = records(folder / "hf-execution.jsonl")
        rows = [row for row in evidence if set(row["ids"]) & rids]
        if any(not set(row["ids"]) <= rids or row["steps"] != 8 for row in rows):
            raise ValueError("HF evidence contains mismatched requests or steps")
        covered = {rid for row in rows for rid in row["ids"]}
        sizes = [size for row in rows for size in row["forward_batch_sizes"]]
        extra = {"event_unit": "HF encoder forward, including clean commits"}
    else:

        def trace(marker):
            with (folder / "native.log").open() as handle:
                return [
                    json.loads(line.split(marker, 1)[1])
                    for line in handle
                    if marker in line
                ]

        starts = [
            row
            for row in trace("sigma_matched_execution_json=")
            if set(row["request_ids"]) & rids
        ]
        ends = [
            row
            for row in trace("sigma_matched_completion_json=")
            if set(row["request_ids"]) & rids
        ]
        if (
            any(row["steps"] != 8 or row["sampler"] != "ddim" for row in starts)
            or [(r["sequence"], r["request_ids"]) for r in starts]
            != [(r["sequence"], r["request_ids"]) for r in ends]
            or any(
                not set(row["request_ids"]) <= rids
                or row["output_shape"][0] != len(row["request_ids"])
                for row in ends
            )
        ):
            raise ValueError(
                "Native DDIM-8 execution evidence disagrees with completion trace"
            )
        covered = {rid for row in ends for rid in row["request_ids"]}
        sizes = [row["output_shape"][0] for row in ends]
        extra = {
            "event_unit": "native completed denoising block",
            "graph_captures": sum(row["graph_captures_delta"] for row in ends),
            "graph_hits": sum(row["graph_hits_delta"] for row in ends),
        }
    cap = 1 if mode in ("HF1", "I1") else min(8, concurrency)
    if covered != rids or not sizes or max(sizes) > cap:
        raise ValueError("Missing evidence or unexpected physical batch size")
    if cap == 8 and max(sizes) != 8:
        raise ValueError("No actual full B8 event")
    return dict(extra, histogram=dict(Counter(sizes)), maximum=max(sizes))


def run_cell(args, cell, mode, c, seed, data, count):
    if args.mock:
        inventory = None
    else:
        inventory = gpu_check(args.gpu)
    if args.port == args.upstream_port or min(args.port, args.upstream_port) < 33000:
        raise ValueError("Use two different dedicated benchmark ports >=33000")
    with ExitStack() as sockets:
        for port in (args.port, args.upstream_port):
            sock = sockets.enter_context(socket.socket())
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind(("127.0.0.1", port))
    attempt = uuid.uuid4().hex
    folder = cell / attempt
    folder.mkdir(parents=True)
    lock_root = ROOT / "artifacts/cdlm/aiperf"
    lock_root.mkdir(parents=True, exist_ok=True)
    lock_paths = [
        lock_root / f"port-{port}.lock" for port in (args.port, args.upstream_port)
    ]
    if inventory:
        lock_paths.append(lock_root / f"gpu-{inventory[0]}.lock")
    env = {
        **os.environ,
        "PYTHONPATH": f"{ROOT / 'python'}:{ROOT}",
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
    }
    for key in (
        "HF_HOME",
        "HF_MODULES_CACHE",
        "TRITON_CACHE_DIR",
        "XDG_CACHE_HOME",
        "TORCHINDUCTOR_CACHE_DIR",
    ):
        env[key] = str(folder / key.lower())
    env["CUDA_VISIBLE_DEVICES"] = inventory[0] if inventory else ""
    path = ROOT / "examples/cdlm/ddim8.yaml"
    env.update(
        SIGMA_DLLM_CONFIG=str(path),
        SIGMA_CONTEXT_LENGTH="2048",
        SIGMA_MEM_FRACTION_STATIC="0.7",
        SIGMA_STATIC_BENCHMARK=str(int(mode == "I8")),
        SIGMA_TARGET_PYTHON=args.server_python,
        SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION="0",
    )
    # AIPerf needs a standard text tokenizer, not the Sigma model config.
    # The measured prompt and output counts are taken from native IDs.
    client_tokenizer = folder / "client-tokenizer"
    client_tokenizer.mkdir()
    shutil.copyfile(args.model / "tokenizer.json", client_tokenizer / "tokenizer.json")
    write(
        client_tokenizer / "tokenizer_config.json",
        {
            "tokenizer_class": "PreTrainedTokenizerFast",
            "model_max_length": 2048,
        },
    )
    write(
        client_tokenizer / "config.json",
        {
            "model_type": "llama",
            "max_position_embeddings": 2048,
        },
    )
    reasoning = isinstance(data, dict)
    prompts = (
        data["screen" if args.screen or args.mock else "data"] if reasoning else data
    )
    warmup = data["warmup"] if reasoning else data[512:]
    phases = [("warmup", warmup[: max(8, c)]), ("measured", prompts[:count])]
    commands = {}
    for phase, rows in phases:
        if args.dataset == "sharegpt":
            group = (
                "warmup"
                if phase == "warmup"
                else "screen"
                if args.screen or args.mock
                else "data"
            )
            write(folder / f"{phase}-logical.json", data["logical"][group][: len(rows)])
        write(folder / f"{phase}.json", replay(rows, f"{attempt}-{phase}"))
        commands[phase] = client_command(
            args,
            folder / f"{phase}.json",
            folder / phase,
            c,
            len(rows),
            client_tokenizer,
        )
    endpoint = [
        args.server_python,
        "-B",
        str(ROOT / "scripts/cdlm/aiperf_benchmark_endpoint.py"),
        mode,
        "--model",
        str(args.model),
        "--port",
        str(args.port),
        "--upstream-port",
        str(args.upstream_port),
        "--timeout",
        str(args.timeout),
        "--output",
        str(folder),
        "--coalescing-ms",
        str(STATIC_COALESCING_MS),
    ]
    upstream = [
        "bash",
        "scripts/cdlm/launch_server.sh",
        inventory[0] if inventory else "",
        mode,
        str(args.upstream_port),
        str(args.model),
    ]
    client_env = {k: v for k, v in env.items() if k != "PYTHONPATH"}
    client_env["CUDA_VISIBLE_DEVICES"] = ""
    write(
        folder / "manifest.json",
        {
            "mode": mode,
            "c": c,
            "repeat": seed,
            "gpu": inventory,
            "mock": args.mock,
            "revision": REVISION,
            "model": str(args.model),
            "steps": 8,
            "sampler": "ddim",
            "schedule": "edm_sigma",
            "workload_sha256": digest(data),
            "commands": commands,
            "endpoint": endpoint,
            "upstream": upstream,
            "version": args.version,
            "count": count,
            "sources": source_hashes(),
            "aiperf_version": "0.14.0",
            "timeout_seconds": args.timeout,
            "isl": None if reasoning else len(prompts[0]["input_ids"]),
            "osl": prompts[0]["sampling_params"]["max_new_tokens"],
            "dataset": data["dataset"] if reasoning else "synthetic",
            "population": data["population"] if reasoning else None,
            "coalescing_seconds": STATIC_COALESCING_MS / 1000,
            "duration_definition": "last client receipt minus first client send",
        },
    )
    try:
        with ExitStack() as stack:
            for path in sorted(lock_paths):
                lock = stack.enter_context(path.open("a"))
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if inventory:
                gpu_check(args.gpu)
            started = time.monotonic()
            if not args.mock and not mode.startswith("HF"):
                native = launch(stack, upstream, folder / "native.log", env)
                ready(native, args.upstream_port)
            server = launch(
                stack,
                endpoint + (["--mock"] if args.mock else []),
                folder / "ingress.log",
                env,
            )
            ready(server, args.port)
            if inventory and args.dataset == "sharegpt":
                monitors = (
                    (
                        "gpu.csv",
                        [
                            "nvidia-smi",
                            "-i",
                            inventory[0],
                            "-l",
                            "1",
                            "--query-gpu=timestamp,uuid,memory.used,utilization.gpu",
                            "--format=csv",
                        ],
                    ),
                    (
                        "gpu-processes.log",
                        [
                            "nvidia-smi",
                            "pmon",
                            "-i",
                            str(args.gpu),
                            "-s",
                            "um",
                            "-o",
                            "DT",
                        ],
                    ),
                )
                for name, command in monitors:
                    launch(stack, command, folder / name, env)
            startup = time.monotonic() - started
            overhead = {"startup_seconds": startup}
            results = {}
            for phase, _ in phases:
                started = time.monotonic()
                with (folder / f"{phase}.log").open("x") as log:
                    subprocess.run(
                        commands[phase],
                        env=client_env,
                        check=True,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        timeout=args.timeout * (count + 64),
                    )
                overhead[f"{phase}_client_wall_seconds"] = time.monotonic() - started
                files = list((folder / phase).rglob("profile_export.jsonl"))
                if len(files) != 1 or not list(
                    (folder / phase).rglob("profile_export_raw.jsonl")
                ):
                    raise ValueError("Missing AIPerf request or raw exports")
                replay_data = json.loads((folder / f"{phase}.json").read_text())
                prefix = f"{attempt}-{phase}-"
                all_rows = records(folder / "requests.jsonl")
                rows = [row for row in all_rows if str(row["rid"]).startswith(prefix)]
                results[phase] = normalize(replay_data, rows, records(files[0]), c)
                if not args.mock:
                    results[phase]["execution"] = execution(
                        folder,
                        mode,
                        {
                            row["response"]["meta_info"].get(
                                "benchmark_upstream_id", row["rid"]
                            )
                            for row in rows
                        },
                        c,
                    )
                results[phase]["mean_ingress_wait_seconds"] = statistics.mean(
                    row["dispatch"] - row["arrival"] for row in rows
                )
                results[phase]["cohort_histogram"] = dict(
                    Counter(
                        len(members)
                        for members in {
                            tuple(row["members"]) for row in rows if row["members"]
                        }
                    )
                )
            if len(records(folder / "requests.jsonl")) != count + max(8, c):
                raise ValueError("Unexpected ingress traffic")
        receipt = dict(
            status="passed",
            **results["measured"],
            overhead=overhead,
            warmup=results["warmup"],
        )
        if args.dataset == "sharegpt" and inventory:
            samples = []
            with (folder / "gpu.csv").open() as handle:
                for row in list(csv.reader(handle))[1:]:
                    try:
                        samples.append((int(row[2].split()[0]), int(row[3].split()[0])))
                    except (IndexError, ValueError):
                        continue
            receipt["gpu_telemetry"] = {
                "samples": len(samples),
                "sampled_peak_memory_mib": max(
                    (row[0] for row in samples), default=None
                ),
                "sampled_mean_utilization_percent": statistics.mean(
                    row[1] for row in samples
                )
                if samples
                else None,
            }
    except Exception as exc:
        receipt = dict(status="failed", reason=str(exc))
    write(folder / "validity.partial", receipt)
    (folder / "validity.partial").replace(folder / "validity.json")
    return receipt["status"]


def estimate(args):
    total_seconds = 0
    cell_seconds = {}
    missing = []
    count = args.subset or 512
    for mode in args.modes:
        for c in args.concurrency:
            paths = sorted(
                (args.output / "screen" / mode / str(c)).glob("*/*/validity.json"),
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )
            passed = [
                json.loads(p.read_text())
                for p in paths
                if not json.loads(p.with_name("manifest.json").read_text())["mock"]
            ]
            row = next((row for row in passed if row["status"] == "passed"), None)
            if row is None:
                missing.append((mode, c))
                continue
            overhead = row["overhead"]
            seconds = (
                overhead["startup_seconds"]
                + overhead["warmup_client_wall_seconds"]
                + max(
                    0,
                    overhead["measured_client_wall_seconds"] - row["duration_seconds"],
                )
                + min(count, max(64, 8 * c)) * row["duration_seconds"] / row["requests"]
            )
            cell_seconds[mode, c] = seconds
            total_seconds += seconds * len(args.repeats)
    print(
        json.dumps(
            {
                "estimated_gpu_hours_for_screened_cells": total_seconds / 3600,
                "missing_screens": missing,
                "estimate_scope": "Screened cells only; assumes measured request rate transfers to formal profiles",
                "repeats": len(args.repeats),
            },
            indent=2,
        )
    )


def report(args):
    results = []
    sharegpt = {}
    workloads = {}
    for seed in REPEATS:
        path = args.output / f"workload-{seed}.json"
        workloads[seed] = digest(json.loads(path.read_text()))
    current_sources = source_hashes()
    if args.dataset == "sharegpt":
        for seed in REPEATS:
            path = args.output / f"workload-{seed}.json"
            value = json.loads(path.read_text())
            checksum = path.with_suffix(".sha256").read_text().strip()
            if digest(value) != checksum or value["dataset"] != "sharegpt":
                raise ValueError(f"Invalid ShareGPT manifest for repeat {seed}")
            sharegpt[seed] = (checksum, value)
    for mode in MODES:
        for c in CONCURRENCY:
            runs = []
            failed_attempts = 0
            for seed in REPEATS:
                matches = []
                for path in sorted(
                    (args.output / "formal" / mode / str(c) / str(seed)).glob(
                        "*/validity.json"
                    )
                ):
                    receipt = json.loads(path.read_text())
                    identity = json.loads(path.with_name("manifest.json").read_text())
                    if (
                        identity["workload_sha256"] != workloads[seed]
                        or identity.get("sources") != current_sources
                        or identity.get("revision") != REVISION
                        or identity.get("dataset") != (args.dataset or "synthetic")
                        or (identity["mode"], identity["c"], identity["repeat"])
                        != (mode, c, seed)
                    ):
                        continue
                    if sharegpt:
                        checksum, value = sharegpt[seed]
                        if identity["workload_sha256"] != checksum or identity[
                            "count"
                        ] != min(len(value["data"]), max(64, 8 * c)):
                            continue
                    elif identity["count"] != max(64, 8 * c):
                        continue
                    failed_attempts += receipt["status"] == "failed"
                    if receipt["status"] == "passed" and not identity["mock"]:
                        matches.append(
                            dict(
                                receipt,
                                attempt=str(path.parent),
                                workload=identity["workload_sha256"],
                            )
                        )
                if matches:
                    run = matches[-1]
                    run["attempt"] = str(Path(run["attempt"]).relative_to(args.output))
                    run["effective_request_tps"] = run["tokens"] / (
                        run["requests"] * run["mean_latency"]
                    )
                    runs.append(run)
            item = dict(
                mode=mode,
                c=c,
                runs=runs,
                status="passed" if len(runs) == 3 else "incomplete",
            )
            item["failed_attempts"] = failed_attempts
            if len(runs) == 3:
                for key in (
                    "output_tokens_per_second",
                    "mean_latency",
                    "effective_request_tps",
                    "mean_individual_request_tps",
                ):
                    if any(key not in row for row in runs):
                        continue
                    values = [row[key] for row in runs]
                    item[key] = statistics.mean(values)
                    item[key + "_sd"] = statistics.stdev(values)
            results.append(item)
    indexed = {(row["mode"], row["c"]): row for row in results}
    for c in CONCURRENCY:
        for baseline, optimized in (
            ("HF1", "I1"),
            ("HF8", "I8"),
            ("HF8", "C8"),
            ("I8", "C8"),
            ("HF1", "HF8"),
            ("I1", "I8"),
        ):
            a, b = indexed[baseline, c], indexed[optimized, c]
            if (
                a["status"] == b["status"] == "passed"
                and [
                    (
                        row["workload"],
                        row["requests"],
                        None if args.dataset else row["tokens"],
                    )
                    for row in a["runs"]
                ]
                == [
                    (
                        row["workload"],
                        row["requests"],
                        None if args.dataset else row["tokens"],
                    )
                    for row in b["runs"]
                ]
                and a["output_tokens_per_second"] > 0
            ):
                b.setdefault("ratios", {})[baseline] = {
                    "throughput_speedup": b["output_tokens_per_second"]
                    / a["output_tokens_per_second"],
                    "mean_latency_reduction": 1 - b["mean_latency"] / a["mean_latency"],
                }
    out = args.output / ("report-" + uuid.uuid4().hex)
    out.mkdir()
    write(out / "comparison.json", results)
    if args.dataset == "sharegpt":
        workloads = [
            dict(
                repeat=seed,
                sha256=checksum,
                sampled_lengths=value["sampled_lengths"],
                **value["provenance"],
            )
            for seed, (checksum, value) in sharegpt.items()
        ]
        write(
            out / "protocol.json",
            {
                "workloads": workloads,
                "complete_cells": sum(row["status"] == "passed" for row in results),
                "successful_profiles": sum(len(row["runs"]) for row in results),
                "timing": "Closed-loop non-streaming E2E, from first client send to last receipt",
                "uncertainty": "Sample SD across repeats. Tail percentiles are descriptive at small N.",
                "counts_by_concurrency": {
                    c: min(len(sharegpt[17][1]["data"]), max(64, 8 * c))
                    for c in CONCURRENCY
                },
                "accuracy": "Not scored",
                "generation_only_tps": "Unavailable across backends",
            },
        )
    with (out / "comparison.csv").open("x") as handle:
        fields = [
            "mode",
            "c",
            "status",
            "output_tokens_per_second",
            "output_tokens_per_second_sd",
            "mean_latency",
            "mean_latency_sd",
            "effective_request_tps",
            "effective_request_tps_sd",
            "mean_individual_request_tps",
            "mean_individual_request_tps_sd",
        ]
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(results)
    missing = sum(row["status"] != "passed" for row in results)
    if args.require_complete and missing:
        raise RuntimeError(f"{missing} incomplete cells; partial tables saved in {out}")
    if not any(row["status"] == "passed" for row in results):
        print(f"No complete cells to plot. Tables saved in {out}")
        return
    try:
        import matplotlib
    except ImportError:
        if args.require_complete:
            raise RuntimeError(
                f"Matplotlib required to render release figures; tables saved in {out}"
            )
        print(
            f"Tables saved in {out}; use an approved Python environment with matplotlib for figures."
        )
        return
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for stem, x, y, log_y in (
        ("concurrency_vs_throughput", "c", "output_tokens_per_second", False),
        ("concurrency_vs_latency", "c", "mean_latency", False),
        ("throughput_vs_latency", "output_tokens_per_second", "mean_latency", False),
        ("concurrency_vs_throughput_log2x", "c", "output_tokens_per_second", False),
        ("concurrency_vs_latency_log2xy", "c", "mean_latency", True),
        (
            "throughput_vs_latency_log2y",
            "output_tokens_per_second",
            "mean_latency",
            True,
        ),
        (
            "throughput_vs_request_tps",
            "effective_request_tps",
            "output_tokens_per_second",
            False,
        ),
        *(
            (
                (
                    "throughput_vs_individual_tps",
                    "mean_individual_request_tps",
                    "output_tokens_per_second",
                    False,
                ),
            )
            if args.dataset
            else ()
        ),
    ):
        if log_y and any(row[y] <= 0 for row in results if row["status"] == "passed"):
            raise ValueError(f"{stem} requires positive latency")
        figure, ax = plt.subplots(layout="constrained")
        for i, (mode, label) in enumerate(
            zip(
                MODES,
                (
                    "HF B=1",
                    "Intra-only B=1",
                    "HF B=8",
                    "Intra-only B=8",
                    "Combined B=8",
                ),
            )
        ):
            items = [row for row in results if row["mode"] == mode]
            ax.errorbar(
                [row.get(x, float("nan")) for row in items],
                [row.get(y, float("nan")) for row in items],
                xerr=(
                    [row.get(x + "_sd", float("nan")) for row in items]
                    if x in {"effective_request_tps", "mean_individual_request_tps"}
                    else None
                ),
                yerr=[row.get(y + "_sd", float("nan")) for row in items],
                marker="os^Dv"[i],
                label=label,
            )
            if x != "c":
                for row in items:
                    if row["status"] == "passed":
                        ax.annotate(
                            str(row["c"]),
                            (row[x], row[y]),
                            textcoords="offset points",
                            xytext=(3, 3),
                        )
        if x == "c":
            ax.set_xscale("log", base=2)
            ax.set_xticks(CONCURRENCY, labels=CONCURRENCY)
        if log_y:
            ax.set_yscale("log", base=2)
        labels = {
            "c": "Client concurrency",
            "output_tokens_per_second": "Native output tokens/s/GPU",
            "mean_latency": "Mean full request latency (s)",
            "effective_request_tps": "Effective per-request output speed (tok/s/user)",
            "mean_individual_request_tps": "Mean individual end-to-end TPS (tok/s/user)",
        }
        ax.set(
            xlabel=labels[x],
            ylabel=labels[y],
            title="Sigma-3B-Instruct · DDIM-8 · A100 80GB"
            + (
                " · ShareGPT closed-loop replay"
                if args.dataset == "sharegpt"
                else f" · {args.dataset}"
                if args.dataset
                else ""
            ),
        )
        ax.legend()
        for extension in ("png", "pdf"):
            figure.savefig(out / f"{stem}.{extension}", dpi=240)
        plt.close(figure)
    print(out)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("prepare", "check", "run", "report", "estimate"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--model", type=Path, default=os.environ.get("CDLM_MODEL"))
    p.add_argument("--modes", nargs="+", choices=MODES, default=MODES)
    p.add_argument(
        "--concurrency", nargs="+", type=int, choices=CONCURRENCY, default=CONCURRENCY
    )
    p.add_argument("--repeats", nargs="+", type=int, choices=REPEATS, default=REPEATS)
    p.add_argument("--isl", type=int, default=256)
    p.add_argument("--osl", type=int)
    p.add_argument("--dataset", choices=("sharegpt",))
    p.add_argument("--dataset-revision")
    p.add_argument("--dataset-file", type=Path)
    p.add_argument(
        "--subset", type=int, help="Questions per repeat; omit for full test split"
    )
    p.add_argument("--gpu")
    p.add_argument("--port", type=int, default=33080)
    p.add_argument("--upstream-port", type=int, default=33081)
    p.add_argument("--server-python", default=sys.executable)
    p.add_argument("--client", default="aiperf")
    p.add_argument("--timeout", type=int, default=1800)
    p.add_argument("--version", default="local")
    p.add_argument("--screen", action="store_true")
    p.add_argument(
        "--require-complete",
        action="store_true",
        help="Fail release reporting unless all repeats and figures are available",
    )
    p.add_argument("--mock", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    args.output = args.output.resolve()
    if args.require_complete and args.action != "report":
        p.error("--require-complete is only valid for report")
    if args.osl is None:
        args.osl = 512 if args.dataset == "sharegpt" else 256
    if args.subset is not None and (not args.dataset or not 64 <= args.subset <= 512):
        p.error("--subset requires a dataset and at least 64 test questions")
    if args.timeout <= 0:
        p.error("--timeout must be positive")
    if args.action == "estimate":
        estimate(args)
        return
    if args.action == "report":
        report(args)
        return
    if args.model is None:
        p.error(
            "Set CDLM_MODEL or pass --model with the pinned local Instruct snapshot"
        )
    args.model = Path(args.model).absolute()
    if args.model.name != REVISION or not (args.model / "tokenizer.json").is_file():
        p.error(
            "Set --model or CDLM_MODEL to the pinned Instruct snapshot containing tokenizer.json. See scripts/cdlm/README.md."
        )
    plan = [
        (mode, c, seed, max(8, 2 * c) if args.screen or args.mock else max(64, 8 * c))
        for seed in args.repeats
        for c in args.concurrency
        for mode in args.modes
    ]
    if args.dataset == "sharegpt":
        plan = [
            (
                mode,
                c,
                seed,
                count if args.screen or args.mock else min(count, args.subset or 512),
            )
            for mode, c, seed, count in plan
        ]
    if args.dry_run:
        print(json.dumps(plan))
        return
    if args.action == "prepare":
        args.output.mkdir(parents=True, exist_ok=True)
        sharegpt = (
            prepare_sharegpt(args, *tokenizer_and_stops(args.model))
            if args.dataset == "sharegpt"
            else None
        )
        for seed in args.repeats:
            data = (
                sharegpt[seed]
                if sharegpt
                else manifest(args.model, args.isl, args.osl, seed)
            )
            path = args.output / f"workload-{seed}.json"
            if path.exists() and json.loads(path.read_text()) != data:
                raise ValueError(f"Frozen workload differs: {path}")
            if not path.exists():
                write(path, data)
            if sharegpt:
                hash_path = path.with_suffix(".sha256")
                checksum = digest(data)
                if hash_path.exists() and hash_path.read_text().strip() != checksum:
                    raise ValueError(f"Invalid manifest digest: {hash_path}")
                if not hash_path.exists():
                    with hash_path.open("x") as handle:
                        handle.write(checksum + "\n")
                print(
                    json.dumps(
                        {
                            "repeat": seed,
                            "manifest": str(path),
                            "sha256": checksum,
                            **data["provenance"],
                            "sampled_lengths": data["sampled_lengths"],
                        }
                    )
                )
        return
    client_path = shutil.which(args.client)
    if client_path is None:
        p.error(
            "AIPerf is unavailable; install the pinned client in its separate environment"
        )
    args.client = os.path.abspath(client_path)
    client_python = Path(args.client).with_name("python")
    version = subprocess.check_output(
        [
            str(client_python),
            "-I",
            "-c",
            'from importlib.metadata import version; print(version("aiperf"))',
        ],
        text=True,
    ).strip()
    if version != "0.14.0":
        p.error(f"Expected AIPerf 0.14.0, found {version}")
    help_text = subprocess.check_output(
        [args.client, "profile", "--help"],
        text=True,
        env={k: v for k, v in os.environ.items() if k != "PYTHONPATH"},
    )
    missing = [
        flag
        for flag in client_command(args, Path("inputs"), Path("out"), 1, 1)
        if flag.startswith("--") and flag not in help_text
    ]
    if missing:
        p.error(f"Installed AIPerf CLI is incompatible: {missing}")
    if args.action == "check":
        if args.dataset == "sharegpt":
            for seed in args.repeats:
                path = args.output / f"workload-{seed}.json"
                value = json.loads(path.read_text())
                if digest(value) != path.with_suffix(".sha256").read_text().strip():
                    p.error(f"Invalid frozen manifest: {path}")
                if (
                    value["dataset"] != "sharegpt"
                    or value["provenance"]["cap"] != args.osl
                ):
                    p.error(f"Different dataset or cap: {path}")
        print("CLI flags available; loopback replay must still be verified")
        return
    if not args.mock and args.gpu is None:
        p.error("Specify an authorized idle --gpu")
    scope = "mock" if args.mock else "screen" if args.screen else "formal"
    failed = False
    for mode, c, seed, count in plan:
        cell = args.output / scope / mode / str(c) / str(seed)
        data = json.loads((args.output / f"workload-{seed}.json").read_text())
        if args.dataset == "sharegpt":
            hash_path = args.output / f"workload-{seed}.sha256"
            if (
                digest(data) != hash_path.read_text().strip()
                or data["dataset"] != args.dataset
                or len(data["data"]) != (args.subset or 512)
                or data["provenance"]["cap"] != args.osl
            ):
                p.error("Run does not match the frozen ShareGPT workload")
        elif (
            not isinstance(data, list)
            or len(data) != 576
            or any(
                len(row["input_ids"]) != args.isl
                or row["sampling_params"]["max_new_tokens"] != args.osl
                for row in data
            )
        ):
            p.error("Run geometry does not match the prepared workload")
        compatible = False
        for path in cell.glob("*/validity.json"):
            valid = json.loads(path.read_text())
            identity = json.loads(path.with_name("manifest.json").read_text())
            compatible |= (
                valid["status"] == "passed"
                and identity["workload_sha256"] == digest(data)
                and identity["count"] == count
                and identity["version"] == args.version
                and identity["model"] == str(args.model)
                and identity.get("sources") == source_hashes()
                and identity.get("timeout_seconds") == args.timeout
            )
        if not compatible:
            status = run_cell(args, cell, mode, c, seed, data, count)
            print(mode, c, seed, status, flush=True)
            failed |= status != "passed"
    raise SystemExit(int(failed))


def interrupt_owned_processes(_signal, _frame):
    raise SystemExit(143)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, interrupt_owned_processes)
    main()
