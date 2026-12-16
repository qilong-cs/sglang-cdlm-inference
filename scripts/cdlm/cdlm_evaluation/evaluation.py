"""Manifest preparation, generation, scoring, replay, status, and reporting."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import platform
import sys
import time
from pathlib import Path
from typing import Any

from .backends import HFBackend, SGLangBackend
from .common import (
    GenerationRequest,
    ModelIdentity,
    ScientificProfile,
    canonical_hash,
    dataclass_dict,
    load_profile,
    sha256_file,
)
from .data import (
    BENCHMARKS,
    build_prompt,
    dataset_items,
    load_gsm8k_fixture,
    load_historical_prompt_records,
    load_rows,
    make_manifest,
)
from .dispatcher import dispatch
from .metrics import (
    aggregate_scores,
    comparison_eligibility,
    paired_counts,
    performance,
)
from .scoring import (
    audit_math500,
    configure_ifeval_nltk,
    load_historical_math500_audit,
    score_generation,
)
from .store import ArtifactStore


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _model_identity(model_path: Path, profile: ScientificProfile) -> ModelIdentity:
    config = model_path / "config.json"
    tokenizer_candidates = [
        model_path / "tokenizer.json",
        model_path / "tokenizer_config.json",
        model_path / "chat_template.jinja",
    ]
    if not config.is_file():
        raise FileNotFoundError(f"Missing local model config: {config}")
    tokenizer_files = [path for path in tokenizer_candidates if path.is_file()]
    if not tokenizer_files:
        raise FileNotFoundError("No tokenizer identity files found in local snapshot")
    tokenizer_digest = hashlib.sha256(
        b"".join(
            path.name.encode() + b"\0" + path.read_bytes() for path in tokenizer_files
        )
    ).hexdigest()
    index = model_path / "model.safetensors.index.json"
    weights = None
    if index.is_file():
        index_value = json.loads(index.read_text(encoding="utf-8"))
        shard_names = sorted(set(index_value.get("weight_map", {}).values()))
        if not shard_names or any(
            not (model_path / name).is_file() for name in shard_names
        ):
            raise RuntimeError(
                "Model index does not resolve to a complete local shard inventory"
            )
        weight_inventory = {
            "index_sha256": sha256_file(index),
            "shards": [
                {
                    "name": name,
                    "sha256": sha256_file(model_path / name),
                    "size_bytes": (model_path / name).stat().st_size,
                }
                for name in shard_names
            ],
        }
        weights = canonical_hash(weight_inventory, kind="sigma-weight-manifest-v1")
    identity = ModelIdentity(
        profile.model_id,
        profile.model_revision,
        weights,
        tokenizer_digest,
        sha256_file(config),
        evidence_level="fixed_checkpoint_verified"
        if weights
        else "unverified_identity",
    )
    identity.validate()
    return identity


def prepare(
    *,
    store: ArtifactStore,
    manifest_id: str,
    profile_path: Path,
    model_path: Path,
    data_root: Path,
    benchmarks: list[str],
    ifeval_source: Path | None,
    lane: int = 0,
) -> dict[str, Any]:
    profile = load_profile(profile_path)
    if any(name not in BENCHMARKS for name in benchmarks):
        raise ValueError("Unsupported benchmark selection")
    identity = _model_identity(model_path.resolve(), profile)
    items = dataset_items(data_root, benchmarks)

    historical_prompt_receipt = None
    if profile.source_status == "recovered_historical_v5":
        prompts, historical_prompt_receipt = load_historical_prompt_records(
            data_root,
            items,
            profile,
            identity.tokenizer_sha256,
        )
    else:
        try:
            from transformers import AutoTokenizer
        except ImportError as exc:
            raise RuntimeError(
                "Manifest preparation requires transformers for the pinned tokenizer"
            ) from exc
        tokenizer = AutoTokenizer.from_pretrained(
            str(model_path.resolve()),
            trust_remote_code=True,
            local_files_only=True,
        )
        fixture = load_gsm8k_fixture(data_root) if "gsm8k" in benchmarks else []
        prompts = [
            build_prompt(tokenizer, item, fixture, identity.tokenizer_sha256)
            for item in items
        ]

    manifest = make_manifest(
        profile,
        items,
        prompts,
        manifest_id=manifest_id,
        model_identity=dataclass_dict(identity),
        lane=lane,
    )

    math_summary = None
    audit_rows: list[dict[str, Any]] = []
    if "math500" in benchmarks:
        math_rows = load_rows(data_root, "math500")
        if profile.source_status == "recovered_historical_v5":
            audit_rows, math_summary = load_historical_math500_audit(
                data_root,
                math_rows,
            )
        else:
            audit_rows, math_summary = audit_math500(math_rows)
        if math_summary["status"] != "passed":
            raise RuntimeError("MATH-500 gold audit did not pass 500/500")

    if "ifeval" in benchmarks and (
        ifeval_source is None or not (ifeval_source / "evaluation_lib.py").is_file()
    ):
        raise RuntimeError("IFEval preparation requires a pinned local checker source")

    # Commit only after every validation above succeeds. This prevents a failed
    # preflight from freezing a partial immutable manifest.
    directory = store.manifest_dir(manifest_id)
    store.write_once(directory / "manifest.json", manifest)
    store.write_jsonl_once(
        directory / "prompts.jsonl",
        [
            {**dataclasses.asdict(row), "input_ids": list(row.input_ids)}
            for row in prompts
        ],
    )
    store.write_jsonl_once(
        directory / "references.jsonl",
        [
            {
                "benchmark": item.benchmark,
                "item_id": item.item_id,
                "reference": dict(item.reference),
                "source_row_sha256": item.source_row_sha256,
                "prompt_fields": dict(item.prompt_fields),
            }
            for item in items
        ],
    )
    if math_summary is not None:
        store.write_jsonl_once(
            directory / "gold_audit/math500_gold_audit.jsonl",
            audit_rows,
        )
        store.write_once(
            directory / "gold_audit/math500_summary.json",
            math_summary,
        )

    counts = manifest["expected_counts"]
    smoke_entries = []
    for benchmark in benchmarks:
        selected = [
            entry for entry in manifest["entries"] if entry["benchmark"] == benchmark
        ][:8]
        smoke_entries.extend(selected)
    subset = {
        "schema_version": 1,
        "parent_manifest_sha256": manifest["manifest_sha256"],
        "kind": "smoke",
        "selection_policy": "first_eight_stable_ids_per_benchmark_predeclared",
        "entries": smoke_entries,
    }
    store.write_once(
        directory / "subsets/smoke.json",
        {
            **subset,
            "subset_sha256": canonical_hash(subset, kind="sigma-subset-v1"),
        },
    )
    provenance = {
        "schema_version": 1,
        "status": "prepared_not_generated",
        "profile_path": str(profile_path.resolve()),
        "profile_sha256": sha256_file(profile_path),
        "model_path": str(model_path.resolve()),
        "data_root": str(data_root.resolve()),
        "ifeval_source": (str(ifeval_source.resolve()) if ifeval_source else None),
        "python": sys.version,
        "platform": platform.platform(),
        "math_gold_audit": math_summary,
        "historical_prompt_receipt": historical_prompt_receipt,
    }
    store.write_once(directory / "provenance.json", provenance)
    return {
        "status": "prepared",
        "manifest_id": manifest_id,
        "manifest_sha256": manifest["manifest_sha256"],
        "counts": counts,
        "smoke_count": len(smoke_entries),
    }


def _load_manifest(
    store: ArtifactStore, manifest_id: str
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    directory = store.manifest_dir(manifest_id)
    return (
        store.read_json(directory / "manifest.json"),
        read_jsonl(directory / "prompts.jsonl"),
        read_jsonl(directory / "references.jsonl"),
    )


def _selected_entries(
    store: ArtifactStore, manifest_id: str, run_kind: str, manifest: dict[str, Any]
) -> list[dict[str, Any]]:
    if run_kind == "full":
        return list(manifest["entries"])
    if run_kind != "smoke":
        raise ValueError("run_kind must be smoke or full")
    subset = store.read_json(store.manifest_dir(manifest_id) / "subsets/smoke.json")
    if subset.get("parent_manifest_sha256") != manifest["manifest_sha256"]:
        raise RuntimeError("Smoke subset parent mismatch")
    return list(subset["entries"])


def run_generation(
    *,
    store: ArtifactStore,
    run_id: str,
    manifest_id: str,
    run_kind: str,
    backend_name: str,
    variant: str,
    endpoints: list[str],
    concurrency: int,
    expected_policy_version: str | None,
    model_path: Path | None = None,
    physical_gpu: str | None = None,
) -> dict[str, Any]:
    manifest, prompts, _references = _load_manifest(store, manifest_id)
    entries = _selected_entries(store, manifest_id, run_kind, manifest)
    prompt_by_key = {(row["benchmark"], row["item_id"]): row for row in prompts}
    run_dir = store.run_dir(run_id)
    lock = store.acquire_lock(run_id)
    started_utc = time.time()
    try:
        config = {
            "schema_version": 1,
            "run_id": run_id,
            "run_kind": run_kind,
            "manifest_id": manifest_id,
            "manifest_sha256": manifest["manifest_sha256"],
            "scientific_digest": manifest["scientific_digest"],
            "model_identity": manifest["model_identity"],
            "backend": backend_name,
            "variant": variant,
            "endpoints": endpoints,
            "concurrency_per_replica": concurrency,
            "expected_policy_version": expected_policy_version,
            "physical_gpu": physical_gpu,
        }
        config_path = run_dir / "config.json"
        previous = store.read_json(config_path) if config_path.exists() else None
        if previous is None or "model_path" in previous:
            recorded_path = previous.get("model_path") if previous else None
            if model_path is None and recorded_path is not None:
                model_path = Path(recorded_path)
            config["model_path"] = (
                str(Path(model_path).resolve()) if model_path else None
            )
        store.write_once(config_path, config)
        store.write_once(
            run_dir / "manifest_ref.json",
            {
                "manifest_id": manifest_id,
                "manifest_sha256": manifest["manifest_sha256"],
                "expected_logical_keys": [entry["logical_key"] for entry in entries],
            },
        )
        committed = {path.stem for path in (run_dir / "generations").glob("*.json")}
        requests = []
        for entry in entries:
            if entry["logical_key"] in committed:
                continue
            prompt = prompt_by_key[(entry["benchmark"], entry["item_id"])]
            requests.append(
                GenerationRequest(
                    request_id=entry["logical_key"],
                    benchmark=entry["benchmark"],
                    item_id=entry["item_id"],
                    prompt_id=entry["prompt_id"],
                    input_ids=tuple(prompt["input_ids"]),
                    max_new_tokens=int(entry["max_new_tokens"]),
                    seed=int(entry["seed"]),
                    scientific_profile=manifest["profile"],
                    scientific_digest=manifest["scientific_digest"],
                    expected_policy_version=expected_policy_version,
                    generation_stop_policy=manifest["scientific_profile_contract"][
                        "generation_stop_policy"
                    ],
                )
            )
        identity = ModelIdentity(**manifest["model_identity"])
        if backend_name == "sglang":
            if not endpoints:
                raise ValueError(
                    "SGLang generation requires explicit endpoints or managed launch"
                )
            backends = [
                SGLangBackend(
                    endpoint,
                    f"replica-{index}",
                    variant,
                    expected_policy_version,
                    Path(model_path) if model_path is not None else None,
                )
                for index, endpoint in enumerate(endpoints)
            ]
        elif backend_name == "hf":
            if len(endpoints) or model_path is None or physical_gpu is None:
                raise ValueError(
                    "HF generation requires --model-path and one explicit --gpus value, not endpoints"
                )
            backends = [HFBackend(model_path, "hf-replica-0", identity, physical_gpu)]
            if concurrency != 1:
                raise ValueError("HF reference concurrency must be one")
        else:
            raise ValueError("backend must be sglang or hf")
        identity_receipts = [backend.verify_identity(identity) for backend in backends]
        store.write_once(
            run_dir / "resource_receipts.json",
            {
                "schema_version": 1,
                "mode": "external_endpoints" if endpoints else "direct_hf_worker",
                "replicas": identity_receipts,
                "owned_processes": [],
            },
        )

        def commit(result: Any) -> None:
            entry = next(
                value for value in entries if value["logical_key"] == result.request_id
            )
            payload = {
                "schema_version": 1,
                "status": "generated",
                "logical_key": entry["logical_key"],
                "benchmark": result.benchmark,
                "item_id": result.item_id,
                "request_id": result.request_id,
                "output_ids": list(result.output_ids),
                "raw_text": result.raw_text,
                "scored_text": result.scored_text,
                "finish_reason": dict(result.finish_reason),
                "requested_seed": result.requested_seed,
                "observed_seed": result.observed_seed,
                "replica_id": result.replica_id,
                "backend": result.backend,
                "variant": result.variant,
                "policy_identity": dataclasses.asdict(result.policy_identity),
                "latency_seconds": result.latency_seconds,
                "prompt_tokens": result.prompt_tokens,
                "cached_tokens": result.cached_tokens,
                "server_metadata": dict(result.server_metadata),
                "manifest_sha256": manifest["manifest_sha256"],
                "scientific_digest": manifest["scientific_digest"],
            }
            store.commit_generation(run_id, entry["logical_key"], payload)

        outcome = dispatch(
            requests, backends, per_replica_concurrency=concurrency, on_result=commit
        )
        for attempt in outcome.attempts:
            store.commit_attempt(
                run_id, attempt.attempt_id, dataclasses.asdict(attempt)
            )
        timing = {
            "schema_version": 1,
            "generation_segment_started_unix": started_utc,
            "generation_window_seconds": outcome.makespan_seconds,
            "new_generations": len(outcome.results),
            "replicas": len(backends),
        }
        segment_id = f"{time.time_ns()}-{os.getpid()}"
        store.write_once(run_dir / "timing/segments" / f"{segment_id}.json", timing)
        return {
            "status": "generation_complete",
            "run_id": run_id,
            "new_generations": len(outcome.results),
            "reused_generations": len(committed),
            "expected": len(entries),
        }
    finally:
        ArtifactStore.release_lock(lock)


def score_run(
    *,
    store: ArtifactStore,
    run_id: str,
    score_revision: str,
    ifeval_source: Path | None,
) -> dict[str, Any]:
    run_dir = store.run_dir(run_id)
    config = store.read_json(run_dir / "config.json")
    manifest, prompts, references = _load_manifest(store, config["manifest_id"])
    reference_map = {(row["benchmark"], row["item_id"]): row for row in references}
    math_path = (
        store.manifest_dir(config["manifest_id"])
        / "gold_audit/math500_gold_audit.jsonl"
    )
    math_map = (
        {row["task_id"]: row for row in read_jsonl(math_path)}
        if math_path.is_file()
        else {}
    )
    generation_paths = sorted((run_dir / "generations").glob("*.json"))
    scored = 0
    reused = 0
    scorer_manifest = {
        "schema_version": 1,
        "score_revision": score_revision,
        "scorer_id": "sigma_three_benchmark_v1",
        "benchmarks": list(manifest["benchmarks"]),
        "ifeval_source": str(ifeval_source.resolve()) if ifeval_source else None,
        "ifeval_nltk_data": str(configure_ifeval_nltk()) if ifeval_source else None,
        "math_gold_audit_sha256": sha256_file(math_path)
        if math_path.is_file()
        else None,
    }
    store.write_once(
        run_dir / "scores" / f"{score_revision}.manifest.json", scorer_manifest
    )
    for path in generation_paths:
        generation = store.read_json(path)
        key = (generation["benchmark"], generation["item_id"])
        score_path = run_dir / "scores" / score_revision / f"{path.stem}.json"
        if score_path.is_file():
            existing_score = store.read_json(score_path)
            expected_identity = {
                "generation_sha256": generation["generation_record_sha256"],
                "benchmark": key[0],
                "item_id": key[1],
                "scorer_revision": score_revision,
            }
            mismatches = {
                field: {"expected": expected, "actual": existing_score.get(field)}
                for field, expected in expected_identity.items()
                if existing_score.get(field) != expected
            }
            if mismatches:
                raise RuntimeError(
                    f"Existing score identity mismatch for {score_path}: {mismatches}"
                )
            reused += 1
            continue
        reference_row = reference_map[key]
        if generation.get("status") == "legacy_generation_reference":
            legacy_path = Path(generation["legacy_path"]).resolve()
            if (
                not legacy_path.is_file()
                or sha256_file(legacy_path) != generation["legacy_sha256"]
            ):
                raise RuntimeError(
                    f"Legacy generation reference changed: {legacy_path}"
                )
            legacy = store.read_json(legacy_path)
            text = legacy.get("scored_continuation")
            if not isinstance(text, str):
                raise RuntimeError(
                    f"Legacy generation lacks scored text: {legacy_path}"
                )
        else:
            text = generation["scored_text"]
        result = score_generation(
            benchmark=key[0],
            item_id=key[1],
            generation_sha256=generation["generation_record_sha256"],
            text=text,
            reference=reference_row["reference"],
            scorer_revision=score_revision,
            prompt=str(next(iter(reference_row["prompt_fields"].values()))),
            math_audit=math_map.get(key[1]),
            ifeval_source=ifeval_source,
        )
        store.commit_score(
            run_id, score_revision, path.stem, dataclasses.asdict(result)
        )
        scored += 1
    total = scored + reused
    return {
        "status": "scoring_complete"
        if total == len(generation_paths)
        else "scoring_partial",
        "scores": total,
        "new_scores": scored,
        "reused_scores": reused,
        "generations": len(generation_paths),
        "score_revision": score_revision,
    }


def status(
    store: ArtifactStore, run_id: str, score_revision: str | None = None
) -> dict[str, Any]:
    run_dir = store.run_dir(run_id)
    if not run_dir.is_dir():
        return {"workflow_status": "not_run", "run_id": run_id}
    config_path = run_dir / "config.json"
    if not config_path.is_file():
        return {
            "workflow_status": "partial",
            "run_id": run_id,
            "reason": "missing_config",
        }
    config = store.read_json(config_path)
    ref = store.read_json(run_dir / "manifest_ref.json")
    expected = set(ref["expected_logical_keys"])
    generated = {path.stem for path in (run_dir / "generations").glob("*.json")}
    scores = (
        {path.stem for path in (run_dir / "scores" / score_revision).glob("*.json")}
        if score_revision
        else set()
    )
    return {
        "run_id": run_id,
        "workflow_status": "complete" if generated == expected else "partial",
        "coverage_status": "complete"
        if generated == expected and (score_revision is None or scores == expected)
        else "partial",
        "expected": len(expected),
        "generated": len(generated),
        "scored": len(scores),
        "pending_generation": len(expected - generated),
        "pending_score": len(expected - scores) if score_revision else None,
        "backend": config["backend"],
        "variant": config["variant"],
        "score_revision": score_revision,
    }


def _summary_rows(report: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for benchmark, value in sorted(report["accuracy"].items()):
        metrics = value.get("metrics", {})
        for metric, result in sorted(metrics.items()):
            rows.append(
                {
                    "benchmark": benchmark,
                    "metric": metric,
                    "correct": result.get("correct"),
                    "total": result.get("total"),
                    "accuracy": result.get("accuracy"),
                    "expected_items": value.get("expected"),
                    "scores_present": value.get("scores_present"),
                    "unresolved": value.get("unresolved"),
                }
            )
    return rows


def _write_complete_report_exports(
    store: ArtifactStore,
    report_dir: Path,
    report: dict[str, Any],
    generations: list[dict[str, Any]],
    scores: list[dict[str, Any]],
) -> None:
    rows = _summary_rows(report)
    headings = [
        "benchmark",
        "metric",
        "correct",
        "total",
        "accuracy",
        "expected_items",
        "scores_present",
        "unresolved",
    ]
    csv_lines = [",".join(headings)]
    for row in rows:
        csv_lines.append(
            ",".join("" if row[key] is None else str(row[key]) for key in headings)
        )
    store.write_once(report_dir / "summary.json", report)
    store.write_jsonl_once(report_dir / "generations.jsonl", generations)
    store.write_jsonl_once(report_dir / "scores.jsonl", scores)
    ArtifactStore.write_bytes_once(
        report_dir / "summary.csv",
        ("\n".join(csv_lines) + "\n").encode("utf-8"),
    )
    markdown = [
        "# Sigma Evaluation Summary",
        "",
        f"- Run: {report['run_id']}",
        f"- Coverage: {report['coverage_status']}",
        f"- Quality status: {report['quality_status']}",
        "",
        "| Benchmark | Metric | Correct | Total | Accuracy |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in rows:
        accuracy = (
            "n/a"
            if row["accuracy"] is None
            else f"{100.0 * float(row['accuracy']):.4f}%"
        )
        markdown.append(
            f"| {row['benchmark']} | {row['metric']} | {row['correct']} | "
            f"{row['total']} | {accuracy} |"
        )
    ArtifactStore.write_bytes_once(
        report_dir / "summary.md",
        ("\n".join(markdown) + "\n").encode("utf-8"),
    )


def summarize(
    store: ArtifactStore,
    run_id: str,
    score_revision: str,
    require_complete: bool = False,
) -> dict[str, Any]:
    state = status(store, run_id, score_revision)
    run_dir = store.run_dir(run_id)
    config = store.read_json(run_dir / "config.json")
    manifest = store.read_json(
        store.manifest_dir(config["manifest_id"]) / "manifest.json"
    )
    generations = [
        store.read_json(path)
        for path in sorted((run_dir / "generations").glob("*.json"))
    ]
    scores = [
        store.read_json(path)
        for path in sorted((run_dir / "scores" / score_revision).glob("*.json"))
    ]
    timing_segments = [
        store.read_json(path)
        for path in sorted((run_dir / "timing/segments").glob("*.json"))
    ]
    timing = (
        {
            "generation_window_seconds": sum(
                float(segment["generation_window_seconds"])
                for segment in timing_segments
            ),
            "replicas": max(
                (int(segment["replicas"]) for segment in timing_segments),
                default=0,
            ),
        }
        if timing_segments
        else {}
    )
    report = {
        "schema_version": 1,
        **state,
        "manifest_sha256": manifest["manifest_sha256"],
        "scientific_digest": manifest["scientific_digest"],
        "model_identity": manifest["model_identity"],
        "accuracy": aggregate_scores(scores, manifest["expected_counts"]),
        "performance": performance(
            generations,
            timing.get("generation_window_seconds"),
            timing.get("replicas"),
        ),
        "comparison_status": "unmatched",
        "quality_status": "not_established",
        "performance_status": "measured" if timing else "not_measured",
        "cleanup_status": "not_applicable_external",
    }
    if require_complete and state["coverage_status"] != "complete":
        raise RuntimeError("Run is not complete for the requested score revision")
    if state["coverage_status"] == "complete":
        _write_complete_report_exports(
            store,
            run_dir / "reports" / score_revision,
            report,
            generations,
            scores,
        )
    return report


def compare(
    store: ArtifactStore, reference_run: str, candidate_run: str, score_revision: str
) -> dict[str, Any]:
    left = summarize(store, reference_run, score_revision)
    right = summarize(store, candidate_run, score_revision)
    eligibility, reasons = comparison_eligibility(
        {
            **left,
            **store.read_json(store.run_dir(reference_run) / "config.json"),
            "score_revision": score_revision,
        },
        {
            **right,
            **store.read_json(store.run_dir(candidate_run) / "config.json"),
            "score_revision": score_revision,
        },
    )
    left_scores = [
        store.read_json(path)
        for path in sorted(
            (store.run_dir(reference_run) / "scores" / score_revision).glob("*.json")
        )
    ]
    right_scores = [
        store.read_json(path)
        for path in sorted(
            (store.run_dir(candidate_run) / "scores" / score_revision).glob("*.json")
        )
    ]
    result = {
        "schema_version": 1,
        "reference_run": reference_run,
        "candidate_run": candidate_run,
        "score_revision": score_revision,
        "eligibility": eligibility,
        "eligibility_reasons": reasons,
        "paired": paired_counts(left_scores, right_scores),
        "quality_status": "not_established_without_predeclared_margin",
    }
    store.write_once(
        store.run_dir(candidate_run)
        / "reports"
        / score_revision
        / f"comparison_vs_{reference_run}.json",
        result,
    )
    return result


def replay_legacy(
    *,
    store: ArtifactStore,
    run_id: str,
    manifest_id: str,
    legacy_run: Path,
    legacy_score_root: Path | None = None,
) -> dict[str, Any]:
    manifest, _, _ = _load_manifest(store, manifest_id)
    run_dir = store.run_dir(run_id)
    config = {
        "schema_version": 1,
        "run_id": run_id,
        "run_kind": "legacy_replay",
        "manifest_id": manifest_id,
        "manifest_sha256": manifest["manifest_sha256"],
        "scientific_digest": manifest["scientific_digest"],
        "model_identity": manifest["model_identity"],
        "backend": "historical_hf",
        "variant": "reported_legacy",
        "legacy_run": str(legacy_run.resolve()),
    }
    store.write_once(run_dir / "config.json", config)
    by_identity = {
        (entry["benchmark"], entry["item_id"]): entry for entry in manifest["entries"]
    }
    imported = 0
    missing = []
    for benchmark in manifest["benchmarks"]:
        paths = sorted((legacy_run / "generations" / benchmark).glob("*.json"))
        seen = set()
        for path in paths:
            value = store.read_json(path)
            key = (benchmark, str(value.get("task_id", "")))
            if key not in by_identity:
                continue
            entry = by_identity[key]
            seen.add(key)
            link = {
                "schema_version": 1,
                "status": "legacy_generation_reference",
                "logical_key": entry["logical_key"],
                "benchmark": benchmark,
                "item_id": key[1],
                "legacy_path": str(path.resolve()),
                "legacy_sha256": sha256_file(path),
                "raw_ids_available": isinstance(
                    value.get("completion_token_ids"), list
                ),
                "scored_text_available": isinstance(
                    value.get("scored_continuation"), str
                ),
            }
            store.commit_generation(run_id, entry["logical_key"], link)
            imported += 1
        missing.extend(
            entry["item_id"]
            for entry in manifest["entries"]
            if entry["benchmark"] == benchmark
            and (benchmark, entry["item_id"]) not in seen
        )
    store.write_once(
        run_dir / "manifest_ref.json",
        {
            "manifest_id": manifest_id,
            "manifest_sha256": manifest["manifest_sha256"],
            "expected_logical_keys": [
                entry["logical_key"] for entry in manifest["entries"]
            ],
        },
    )
    return {
        "status": "replay_import_complete" if not missing else "replay_import_partial",
        "imported": imported,
        "expected": len(manifest["entries"]),
        "missing": missing[:100],
        "legacy_scores_supplied": legacy_score_root is not None,
    }
