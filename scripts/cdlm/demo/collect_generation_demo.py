"""Collect single-request, natural-EOS DDIM traces from both benchmark backends."""

import argparse
import csv
import io
import itertools
import json
import os
import re
import socket
import sys
import time
from contextlib import ExitStack
from importlib.metadata import version
from pathlib import Path
from statistics import median

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from aiperf_benchmark_endpoint import hf_generate
from benchmark_aiperf import (
    REVISION,
    ROOT,
    gpu_check,
    launch,
    ready,
    tokenizer_and_stops,
)
from benchmark_helpers import request_json
from hf_reference import SAMPLER, HuggingFace

PROMPTS = (
    "Explain how continuous diffusion language models generate text and how they differ from autoregressive language models.",
    "Explain why the sky appears blue during the day and red during sunset. Provide a detailed explanation that is accessible to a general audience.",
    "Write a short science fiction story about a researcher who discovers an unexpected signal from a distant planet.",
)
WARMUPS = (
    "Describe how a steam engine works.",
    "Explain the importance of wetlands and how they protect nearby communities.",
    "Write a story about a cartographer mapping a moving island.",
)


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def sampler_preflight(model, steps, sampler="ddim"):
    import yaml
    from safetensors import safe_open

    native = yaml.safe_load((ROOT / "examples/cdlm/ddim8.yaml").read_text())
    assert native["sampler"] == SAMPLER["sampler"] == "ddim"
    assert native["time_schedule"] == SAMPLER["time_schedule"] == "edm_sigma"
    assert all(native[k] == SAMPLER[k] for k in ("score_temp", "guidance_scale"))
    assert native["steps"] == 8 and not native["radix_prefix_reuse"]
    key = "gamma_bounds.endpoint_values"
    index = json.loads((model / "model.safetensors.index.json").read_text())
    with safe_open(
        model / index["weight_map"][key], framework="pt", device="cpu"
    ) as shard:
        bounds = shard.get_tensor(key)
    import math

    clean, noisy = bounds.double().tolist()
    low, high = math.exp(clean / 14), math.exp(noisy / 14)
    grid = [14 * math.log(high + i / steps * (low - high)) for i in range(steps + 1)]
    assert all(a > b for a, b in itertools.pairwise(grid))
    assert math.isclose(grid[0], noisy) and math.isclose(grid[-1], clean)
    if steps >= 32:
        native["graph_cache_limit"] = 16
    return {
        "transitions": steps,
        "readout_points": len(grid),
        "rho": 7,
        "gamma_clean_to_noisy_bounds": [clean, noisy],
        "gamma_grid_noisy_to_clean": grid,
        "native_config": dict(native, steps=steps, sampler=sampler),
    }


def validate_export(out, baseline):
    import itertools
    import math

    metadata = json.loads((out / "metadata.json").read_text())
    prompts = json.loads((out / "prompts.json").read_text())
    validation = json.loads((out / "validation.json").read_text())
    stops = set(metadata["sampling_params"]["stop_token_ids"])
    with (out / "summary.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    expected = set(itertools.product(prompts, ("hf", "combined"), range(1, 4)))
    assert len(expected) == len(rows) == 18
    assert {
        (r["prompt_id"], r["backend"], int(r["repetition"])) for r in rows
    } == expected
    for name, backend, rep in sorted(expected):
        stem = f"{backend}_run_{rep:02d}"
        response = json.loads((out / "responses" / f"{name}_{stem}.json").read_text())
        events = [
            json.loads(l)
            for l in (out / "traces" / name / f"{stem}.jsonl").read_text().splitlines()
        ]
        assert response["input_ids"] == prompts[name]["input_ids"]
        timing = response["timing_ns"]
        origin = timing["request_submitted"]
        stamps = [event["timestamp_ns"] for event in events]
        assert stamps == sorted(stamps)
        assert stamps[0] == origin and stamps[-1] == timing["request_completed"]
        assert (
            events[0]["event"] == "request_start"
            and events[-1]["event"] == "request_complete"
        )
        assert (
            timing["first_block_committed"] == stamps[1]
            and timing["last_block_committed"] == stamps[-2]
        )
        assert timing["client_response_arrived"] == (
            stamps[-1] if backend == "combined" else None
        )
        assert all(
            math.isclose(e["elapsed_ms"], (e["timestamp_ns"] - origin) / 1e6)
            for e in events
        )
        ids = []
        for i, event in enumerate(events[1:-1]):
            assert event["event"] == "block_commit" and event["block_index"] == i
            block = event["new_token_ids"]
            assert len(block) == event["new_token_count"] and 0 < len(block) <= 32
            ids.extend(block)
            assert (
                ids == event["cumulative_token_ids"]
                and len(ids) == event["cumulative_token_count"]
            )
            assert event["eos"] == (i == len(events) - 3 and ids[-1] in stops)
        assert (
            ids == response["output_ids"]
            and len(ids)
            == events[-1]["output_token_count"]
            == response["output_tokens"]
        )
        assert events[-2]["cumulative_text"] == response["generated_text"]
        assert not stops.intersection(ids[:-1])
        assert response["finish_reason"] == ("eos" if ids[-1] in stops else "length")
        assert len(ids) == 512 or ids[-1] in stops
    assert len(validation["comparisons"]) == 9 and (
        len(validation["instrumentation"] or []) == 18
        or (
            validation.get("recovered_after_graph_failure") is True
            and validation.get("steady_state") is False
            and validation["instrumentation"] is None
        )
    )
    if metadata["sampler"]["sampler"] == "ddpm":
        for filename in (
            "native_sampler_evidence.json",
            "warmup_graph_validation.json",
            "measured_graph_validation.json",
        ):
            assert json.loads((out / filename).read_text())["passed"], filename
        hf_rows = json.loads((out / "hf_sampler_evidence.json").read_text())
        assert len(hf_rows) == 21 and all(
            row["sampler"] == "ddpm"
            and row["steps"] == 256
            and row["noise_draws_per_row"] == 257 * row["output_blocks_per_row"]
            for row in hf_rows
        )
    validation["offline_integrity"] = "passed"
    write_json(out / "validation.json", validation)
    title = "## Offline validation"
    report_path = out / "report.md"
    report = report_path.read_text().split(title)[0].rstrip()
    report += f"\n\n{title}\n\nAll 18 traces verified. No publication readiness decision is implied by integrity checks. Review the complete responses for readability.\n"
    if baseline:
        with (baseline / "summary.csv").open() as handle:
            prior = list(csv.DictReader(handle))
        baseline_metadata = json.loads((baseline / "metadata.json").read_text())
        baseline_label = f"{baseline_metadata['sampler']['sampler'].upper()}-{baseline_metadata['sampler']['steps']}"
        run_label = (
            f"{metadata['sampler']['sampler'].upper()}-{metadata['sampler']['steps']}"
        )
        report += f"\n| Prompt | Backend | {baseline_label} tokens / ms / tok/s | {run_label} tokens / ms / tok/s |\n|---|---|---:|---:|\n"
        for name, backend in sorted({(n, b) for n, b, _ in expected}):
            values = [
                " / ".join(
                    f"{median(float(r[key]) for r in group if r['prompt_id'] == name and r['backend'] == backend):.2f}"
                    for key in (
                        "output_tokens",
                        "end_to_end_latency_ms",
                        "output_tokens_per_second",
                    )
                )
                for group in (prior, rows)
            ]
            report += f"| {name} | {backend} | {values[0]} | {values[1]} |\n"
    report += "\n| Prompt | Backend | Median first commit (ms) | Median mean inter-commit (ms) |\n|---|---|---:|---:|\n"
    for name, backend in sorted({(n, b) for n, b, _ in expected}):
        group = [r for r in rows if (r["prompt_id"], r["backend"]) == (name, backend)]
        first = median(float(r["time_to_first_block_ms"]) for r in group)
        gaps = [
            float(r["mean_block_latency_ms"])
            for r in group
            if r["mean_block_latency_ms"]
        ]
        gap = f"{median(gaps):.2f}" if gaps else "Unavailable"
        report += f"| {name} | {backend} | {first:.2f} | {gap} |\n"
    report += "\n| Prompt | Backend | Natural EOS | Length cap |\n|---|---|---:|---:|\n"
    for name, backend in sorted({(n, b) for n, b, _ in expected}):
        finishes = [
            r["finish_reason"]
            for r in rows
            if (r["prompt_id"], r["backend"]) == (name, backend)
        ]
        report += f"| {name} | {backend} | {finishes.count('eos')} | {finishes.count('length')} |\n"
    report_path.write_text(report)
    print("Validated 18 complete raw-timestamp traces and updated report.md")


def graph_rows(log, prefix):
    marker = "sigma_matched_completion_json="
    rows = [
        json.loads(line.split(marker, 1)[1])
        for line in log.read_text().splitlines()
        if marker in line
    ]
    return [
        row for row in rows if any(rid.startswith(prefix) for rid in row["request_ids"])
    ]


def assert_replay(rows, expected, receipt):
    seen = {rid for row in rows for rid in row["request_ids"]}
    passed = seen == expected and all(
        row["output_shape"] == [1, 32]
        and len(row["request_ids"]) == 1
        and row["graph_captures_delta"] == 0
        and row["graph_hits_delta"] == 2
        for row in rows
    )
    write_json(
        receipt, {"passed": passed, "expected": sorted(expected), "blocks": rows}
    )
    if not passed:
        raise RuntimeError(f"Graph replay check failed. See {receipt}")


def audit_native_ddpm(log, out):
    executions, completions = {}, {}
    for line in log.read_text().splitlines():
        for marker, rows in (
            ("sigma_matched_execution_json=", executions),
            ("sigma_matched_completion_json=", completions),
        ):
            if marker in line:
                row = json.loads(line.split(marker, 1)[1])
                rows[row["sequence"]] = row
    passed = (
        bool(executions)
        and executions.keys() == completions.keys()
        and all(
            row["sampler"] == "ddpm"
            and row["steps"] == 256
            and completions[sequence]["completed_denoising_steps"] == 256
            and row["request_ids"] == completions[sequence]["request_ids"]
            for sequence, row in executions.items()
        )
    )
    write_json(
        out / "native_sampler_evidence.json",
        {
            "passed": passed,
            "executions": list(executions.values()),
            "completions": list(completions.values()),
        },
    )
    if not passed:
        raise RuntimeError("Native DDPM-256 execution evidence failed validation")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        choices=("preflight", "smoke", "graph", "full", "validate"),
        default="full",
    )
    parser.add_argument("--steps", type=int, choices=(8, 32, 256), default=8)
    parser.add_argument("--sampler", choices=("ddim", "ddpm"), default="ddim")
    parser.add_argument("--quality-approved", action="store_true")
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--gpu")
    parser.add_argument("--port", type=int)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.mode == "validate":
        validate_export(args.output, args.baseline)
        return
    if (args.sampler, args.steps) not in {("ddim", 8), ("ddim", 32), ("ddpm", 256)}:
        parser.error("Select DDIM-8, DDIM-32 or DDPM-256")
    if args.model is None:
        parser.error("--model is required")
    args.model = args.model.resolve()
    if args.model.name != REVISION or not (args.model / "tokenizer.json").is_file():
        parser.error("Use the pinned Instruct snapshot from docs/cdlm-models.md.")
    if args.mode == "preflight":
        print(
            json.dumps(
                sampler_preflight(args.model, args.steps, args.sampler), indent=2
            )
        )
        return
    if args.gpu is None or args.port is None:
        parser.error("Supply --gpu and --port for inference")
    if args.steps >= 32 and args.mode == "full":
        if (
            not args.quality_approved
            or not (args.output / "smoke/quality.json").is_file()
        ):
            parser.error(
                "Complete and inspect the smoke test before supplying --quality-approved"
            )
        quality = json.loads((args.output / "smoke/quality.json").read_text())
        expected_quality = {"steps": args.steps, "revision": REVISION, "responses": 6}
        if args.sampler == "ddpm":
            expected_quality["sampler"] = args.sampler
        if quality != expected_quality:
            parser.error("The sampler smoke receipt is incomplete")
    schedule = sampler_preflight(args.model, args.steps, args.sampler)
    inventory = gpu_check(args.gpu)
    with socket.socket() as port:
        port.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        port.bind(("127.0.0.1", args.port))
    os.environ.update(
        CUDA_VISIBLE_DEVICES=inventory[0], HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1"
    )
    import sglang
    import torch

    out = args.output.resolve()
    smoke = args.mode == "smoke"
    graph_only = args.mode == "graph"
    if smoke:
        out = out / "smoke"
    out.mkdir(parents=True, exist_ok=True)
    # Claim a fresh data subdirectory before writing any files.

    (out / "responses").mkdir()
    write_json(out / "native_sampler.json", schedule["native_config"])
    tokenizer, eos = tokenizer_and_stops(args.model)

    def prompt(text):
        messages = [{"role": "user", "content": text}]
        return {
            "original_prompt": text,
            "formatted_input": tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            ),
            "input_ids": tokenizer.apply_chat_template(
                messages, tokenize=True, add_generation_prompt=True, return_dict=False
            ),
        }

    prompts = {f"prompt_{i:02d}": prompt(text) for i, text in enumerate(PROMPTS, 1)}
    write_json(out / "prompts.json", prompts)
    sampling = {
        "temperature": 0,
        "max_new_tokens": 512,
        "ignore_eos": False,
        "sampling_seed": 17,
        "stop_token_ids": sorted(eos),
    }
    write_json(
        out / "metadata.json",
        {
            "schema_version": 2,
            "model": "nvidia/Nemotron-Labs-Sigma-3B-instruct",
            "revision": REVISION,
            "tokenizer_revision": REVISION,
            "gpu_model": inventory[1],
            "gpu_memory_mib": int(inventory[2]),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "sglang": getattr(sglang, "__version__", None),
            "transformers": version("transformers"),
            "precision": "BF16",
            "sampler": dict(SAMPLER, steps=args.steps, sampler=args.sampler),
            "self_conditioning": True,
            "timestep_schedule": schedule,
            "timestamp_unit": "perf_counter_ns, host monotonic, shared on this host",
            "unavailable_timestamps": [
                "acceptance",
                "prefill_start",
                "prefill_complete",
                "internal_request_completion",
                "block_client_arrival",
            ],
            "radix_cache": False,
            "max_batch_size": 1,
            "client_concurrency": 1,
            "seed": 17,
            "sampling_params": sampling,
            "warmup_prompts": WARMUPS,
            "warmups_per_backend": 3,
            "timing": "Host monotonic clock from before invocation to response return. HF runs in process, Combined uses loopback HTTP. Block events are internal host observations after tokens are available.",
            "execution_mode": args.mode,
        },
    )
    responses, controls = {}, {}
    server_log = args.output.resolve().with_suffix(
        ".smoke.server.local.log" if smoke else ".server.local.log"
    )

    def warmup(backend, invoke):
        for index, text in enumerate(WARMUPS):
            invoke(
                {
                    "rid": f"warm-{index}",
                    "input_ids": prompt(text)["input_ids"],
                    "sampling_params": sampling,
                },
                None,
            )
        print(f"{backend} warmed", flush=True)

    def collect(backend, invoke):
        for name, data in prompts.items():
            for rep in range(1, 2 if smoke else 4):
                for traced in (
                    (True,) if smoke else ((False, True) if rep % 2 else (True, False))
                ):
                    rid = f"demo-{'trace' if traced else 'control'}-{name}-{rep}"
                    marks = [] if traced else None
                    payload = {
                        "rid": rid,
                        "input_ids": data["input_ids"],
                        "sampling_params": sampling,
                    }
                    start = time.perf_counter_ns()
                    result = invoke(payload, marks)
                    stop = time.perf_counter_ns()

                    def elapsed(stamp, start=start):
                        return (stamp - start) / 1e6

                    tokens = result["output_ids"]
                    meta = result["meta_info"]
                    assert meta["seed"] == 17 and meta["id"] == rid
                    assert tokens and len(tokens) <= 512
                    finish = "eos" if tokens[-1] in eos else "length"
                    assert not eos.intersection(tokens[:-1])
                    assert meta["finish_reason"]["type"] in (
                        {"stop"} if finish == "eos" else {"length"}
                    )
                    assert finish == "eos" or len(tokens) == 512
                    key = (name, backend, rep)
                    if not traced:
                        controls[key] = (elapsed(stop), tokens)
                        write_json(
                            out / "responses" / f"{backend}_{rid}.json",
                            {
                                "request_id": rid,
                                "latency_ms": elapsed(stop),
                                "output_ids": tokens,
                            },
                        )
                        continue
                    if backend == "combined":
                        for match in re.finditer(
                            rf"dllm_block_commit {re.escape(rid)} (\d+) (\d+)",
                            server_log.read_text(),
                        ):
                            marks.append(tuple(map(int, match.groups())))
                    ids = {
                        "request_id": rid,
                        "backend": backend,
                        "prompt_id": name,
                        "repetition": rep,
                    }
                    events = [
                        dict(
                            ids,
                            event="request_start",
                            timestamp_ns=start,
                            elapsed_ms=0.0,
                        )
                    ]
                    previous_count, previous_ms, durations = 0, 0.0, []
                    for index, (stamp, raw_count) in enumerate(marks):
                        count = min(raw_count, len(tokens))
                        value = elapsed(stamp)
                        assert (
                            previous_ms <= value <= elapsed(stop)
                            and previous_count < count
                        )
                        latency = value - previous_ms
                        if index:
                            durations.append(latency)
                        events.append(
                            dict(
                                ids,
                                event="block_commit",
                                block_index=index,
                                timestamp_ns=stamp,
                                elapsed_ms=value,
                                block_commitment_ms=value,
                                block_completion_ms=None,
                                client_visible_ms=None,
                                new_token_count=count - previous_count,
                                new_token_ids=tokens[previous_count:count],
                                cumulative_token_ids=tokens[:count],
                                cumulative_token_count=count,
                                cumulative_text=tokenizer.decode(
                                    tokens[:count], skip_special_tokens=True
                                ),
                                block_latency_ms=latency if index else None,
                                cumulative_output_tokens_per_second=count
                                * 1000
                                / value,
                                eos=finish == "eos" and count == len(tokens),
                            )
                        )
                        previous_count, previous_ms = count, value
                    assert previous_count == len(tokens), (rid, marks, len(tokens))
                    assert [
                        tid for event in events[1:] for tid in event["new_token_ids"]
                    ] == tokens
                    events.append(
                        dict(
                            ids,
                            event="request_complete",
                            timestamp_ns=stop,
                            elapsed_ms=elapsed(stop),
                            output_token_count=len(tokens),
                            finish_reason=finish,
                        )
                    )
                    stem = f"{backend}_run_{rep:02d}"
                    directory = out / "traces" / name
                    directory.mkdir(parents=True, exist_ok=True)
                    (directory / f"{stem}.jsonl").write_text(
                        "".join(
                            json.dumps(e, ensure_ascii=False) + "\n" for e in events
                        )
                    )
                    summary = {
                        "prompt_id": name,
                        "backend": backend,
                        "repetition": rep,
                        "seed": 17,
                        "input_tokens": len(data["input_ids"]),
                        "output_tokens": len(tokens),
                        "committed_blocks": len(marks),
                        "prefill_latency_ms": None,
                        "time_to_first_block_ms": events[1]["elapsed_ms"],
                        "time_to_first_visible_output_ms": elapsed(stop),
                        "end_to_end_latency_ms": elapsed(stop),
                        "generation_latency_ms": None,
                        "mean_block_latency_ms": sum(durations) / len(durations)
                        if durations
                        else None,
                        "output_tokens_per_second": len(tokens) * 1000 / elapsed(stop),
                        "finish_reason": finish,
                    }
                    response = dict(
                        data,
                        **summary,
                        request_id=rid,
                        output_ids=tokens,
                        generated_text=tokenizer.decode(
                            tokens, skip_special_tokens=True
                        ),
                        model_evaluations=None,
                        timing_ns={
                            "request_submitted": start,
                            "request_accepted": None,
                            "prefill_started": None,
                            "prefill_completed": None,
                            "first_block_committed": marks[0][0],
                            "last_block_committed": marks[-1][0],
                            "request_completed": stop,
                            "internal_request_completed": None,
                            "client_response_arrived": stop
                            if backend == "combined"
                            else None,
                        },
                    )
                    write_json(out / "responses" / f"{name}_{stem}.json", response)
                    responses[key] = response
            print(f"{backend} {name}: {1 if smoke else 3} traced requests", flush=True)

    hf = None if graph_only else HuggingFace(args.model)

    hf_witness = io.StringIO()

    def hf_request(payload, marks):
        def commit(index):
            marks.append((time.perf_counter_ns(), 32 * index))

        return hf_generate(
            hf,
            [payload],
            hf_witness,
            on_commit=commit if marks is not None else None,
            steps=args.steps,
            sampler=args.sampler,
        )[0]

    if not graph_only:
        warmup("hf", hf_request)
        collect("hf", hf_request)
        hf_rows = [json.loads(line) for line in hf_witness.getvalue().splitlines()]
        if args.sampler == "ddpm":
            write_json(out / "hf_sampler_evidence.json", hf_rows)
            expected_count = len(WARMUPS) + len(prompts) * (1 if smoke else 6)
            assert len(hf_rows) == expected_count and all(
                row["sampler"] == "ddpm"
                and row["steps"] == 256
                and row["noise_draws_per_row"] == 257 * row["output_blocks_per_row"]
                for row in hf_rows
            )
    hf = None
    torch.cuda.empty_cache()

    env = dict(
        os.environ,
        SGLANG_DLLM_TRACE_REQUEST_PREFIX="demo-trace-",
        SIGMA_TARGET_PYTHON=os.sys.executable,
        SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION="0",
        SIGMA_CONTEXT_LENGTH="2048",
        SIGMA_MEM_FRACTION_STATIC="0.7",
        SIGMA_DLLM_CONFIG=str(out / "native_sampler.json"),
    )
    with ExitStack() as stack:
        process = launch(
            stack,
            [
                "bash",
                "scripts/cdlm/launch_server.sh",
                inventory[0],
                "C8",
                str(args.port),
                str(args.model),
                "1",
            ],
            server_log,
            env,
        )
        ready(process, args.port)

        def native_request(payload, _=None):
            return request_json(f"http://127.0.0.1:{args.port}/generate", payload)

        warmup("combined", native_request)
        if args.steps >= 32 and not smoke:
            # Cover all prefix buckets through the output cap before testing replay.
            for name, data in prompts.items():
                covered = native_request(
                    {
                        "rid": f"cover-{name}",
                        "input_ids": data["input_ids"],
                        "sampling_params": dict(sampling, ignore_eos=True),
                    }
                )
                assert len(covered["output_ids"]) == 512, name
            for name, data in prompts.items():
                native_request(
                    {
                        "rid": f"probe-{name}",
                        "input_ids": data["input_ids"],
                        "sampling_params": sampling,
                    }
                )
            probes = graph_rows(server_log, "probe-")
            assert_replay(
                probes,
                {f"probe-{name}" for name in prompts},
                out / "warmup_graph_validation.json",
            )
            print("Graph replay verified for all three prompts", flush=True)
        if graph_only:
            if args.sampler == "ddpm":
                audit_native_ddpm(server_log, out)
            return
        collect("combined", native_request)

    marker = "sigma_matched_completion_json="
    native_rows = [
        json.loads(line.split(marker, 1)[1])
        for line in server_log.read_text().splitlines()
        if marker in line
    ]
    measured_native = [
        row
        for row in native_rows
        if any(rid.startswith("demo-") for rid in row["request_ids"])
    ]
    assert measured_native and all(
        row["output_shape"] == [1, 32] and len(row["request_ids"]) == 1
        for row in measured_native
    )
    executions = [
        json.loads(line.split("sigma_matched_execution_json=", 1)[1])
        for line in server_log.read_text().splitlines()
        if "sigma_matched_execution_json=" in line
    ]
    assert executions and all(
        row["sampler"] == args.sampler and row["steps"] == args.steps
        for row in executions
    )
    if args.sampler == "ddpm":
        audit_native_ddpm(server_log, out)
    if smoke:
        assert len(responses) == 6
        write_json(
            out / "quality.json",
            {
                "steps": args.steps,
                "revision": REVISION,
                "responses": 6,
                **({"sampler": args.sampler} if args.sampler == "ddpm" else {}),
            },
        )
        (out / "report.md").write_text(
            "# Quality smoke test\n\n"
            + "\n\n".join(
                f"## {r['prompt_id']} / {r['backend']} ({r['output_tokens']} tokens)\n\n{r['generated_text']}"
                for r in responses.values()
            )
            + "\n"
        )
        return
    captures = {
        row["request_ids"][0] for row in measured_native if row["graph_captures_delta"]
    }
    if args.steps >= 32:
        assert_replay(
            measured_native,
            {
                f"demo-{kind}-{name}-{rep}"
                for kind in ("trace", "control")
                for name in prompts
                for rep in range(1, 4)
            },
            out / "measured_graph_validation.json",
        )
    else:
        assert not any(rid.startswith("demo-trace-") for rid in captures), captures

    assert len(responses) == len(controls) == 18
    fields = list(summary_fields())
    with (out / "summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(responses.values())
    comparisons, overhead = [], []
    report = [
        "# Single-request generation demo",
        "",
        "Internal block commits share a zero-based host-clock timeline. Responses become visible on return. HF runs in process and Combined includes loopback HTTP.",
        "",
        "| Prompt | HF ms | Combined ms | E2E ratio | HF tok/s | Combined tok/s | tok/s ratio | HF / Combined output tokens (runs 1–3) |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    candidates = []
    for name in prompts:
        runs = [
            [responses[name, backend, rep] for rep in range(1, 4)]
            for backend in ("hf", "combined")
        ]
        times = [median(r["end_to_end_latency_ms"] for r in group) for group in runs]
        rates = [median(r["output_tokens_per_second"] for r in group) for group in runs]
        lengths = [[r["output_tokens"] for r in group] for group in runs]
        report.append(
            f"| {name} | {times[0]:.2f} | {times[1]:.2f} | {times[0] / times[1]:.2f}× | {rates[0]:.2f} | {rates[1]:.2f} | {rates[1] / rates[0]:.2f}× | {lengths[0]} / {lengths[1]} |"
        )
        for a, b in zip(*runs, strict=True):
            x, y = a["output_ids"], b["output_ids"]
            divergence = next(
                (i for i, (u, v) in enumerate(zip(x, y)) if u != v),
                min(len(x), len(y)) if len(x) != len(y) else None,
            )
            comparisons.append(
                {
                    "prompt_id": name,
                    "repetition": a["repetition"],
                    "tokens_match": x == y,
                    "text_matches": a["generated_text"] == b["generated_text"],
                    "first_differing_token_index": divergence,
                    "output_lengths": [len(x), len(y)],
                    "finish_reasons": [a["finish_reason"], b["finish_reason"]],
                }
            )
            candidates.append(
                (
                    args.sampler == "ddpm"
                    and (a["finish_reason"], b["finish_reason"]) != ("eos", "eos"),
                    x != y,
                    abs(len(x) - len(y)),
                    sum(
                        abs(r["end_to_end_latency_ms"] / t - 1)
                        for r, t in zip((a, b), times)
                    ),
                    name,
                    a["repetition"],
                )
            )
    for key, response in responses.items():
        latency, tokens = controls[key]
        overhead.append(
            {
                "prompt_id": key[0],
                "backend": key[1],
                "repetition": key[2],
                "traced_ms": response["end_to_end_latency_ms"],
                "control_ms": latency,
                "relative_delta": response["end_to_end_latency_ms"] / latency - 1,
                "control_graph_capture": key[1] == "combined"
                and f"demo-control-{key[0]}-{key[2]}" in captures,
                "tokens_match": response["output_ids"] == tokens,
            }
        )
    _, _, _, _, name, rep = min(candidates)
    write_json(
        out / "validation.json",
        {
            "trace_integrity": "passed",
            "traces": 18,
            "comparisons": comparisons,
            "instrumentation": overhead,
            "native_graph_evidence": {
                "traced_capture_count": 0,
                "controls_with_capture": sorted(captures),
                "physical_batch_size": 1,
            },
            "representative": {"prompt_id": name, "repetition": rep},
        },
    )
    report += [
        "",
        "E2E ratios describe the measured requests. Compare token rates alongside E2E when output lengths differ.",
        "",
    ]
    for backend in ("hf", "combined"):
        selected = [
            r
            for r in overhead
            if r["backend"] == backend and not r["control_graph_capture"]
        ]
        report.append(
            f"- {backend}: median traced/control latency {median(r['traced_ms'] for r in selected):.2f}/{median(r['control_ms'] for r in selected):.2f} ms, median paired overhead {median(r['relative_delta'] for r in selected):+.2%}."
        )
    report += [
        f"- Candidate for replay: {name}, repetition {rep}. Review the full responses for readability before using the pair.",
        "",
    ]
    (out / "report.md").write_text("\n".join(report))
    (out / "README.md").write_text(
        "Replay each JSONL from elapsed_ms=0. Render cumulative_text at each block_commit and hold the final frame after request_complete. See metadata.json for timing and reproduction, validation.json for parity and overhead, and report.md for results.\n"
    )


def summary_fields():
    return [
        "prompt_id",
        "backend",
        "repetition",
        "seed",
        "input_tokens",
        "output_tokens",
        "committed_blocks",
        "prefill_latency_ms",
        "time_to_first_block_ms",
        "time_to_first_visible_output_ms",
        "end_to_end_latency_ms",
        "generation_latency_ms",
        "mean_block_latency_ms",
        "output_tokens_per_second",
        "finish_reason",
    ]


if __name__ == "__main__":
    main()
