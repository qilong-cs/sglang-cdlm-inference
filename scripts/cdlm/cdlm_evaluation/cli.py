"""Command-line interface for the Sigma Shared Services and Evaluation Engine."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from .evaluation import (
    compare,
    prepare,
    replay_legacy,
    run_generation,
    score_run,
    status,
    summarize,
)
from .store import ArtifactStore

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_ARTIFACT_ROOT = ROOT / "artifacts/cdlm/evaluation"


def csv_values(value: str) -> list[str]:
    values = [item.strip() for item in value.split(",") if item.strip()]
    if not values:
        raise argparse.ArgumentTypeError("expected at least one comma-separated value")
    return values


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--artifact-root", type=Path, default=DEFAULT_ARTIFACT_ROOT)
    sub = result.add_subparsers(dest="command", required=True)
    sub.add_parser("cpu", help="Run pure CPU unit tests; never starts inference")
    prep = sub.add_parser(
        "prepare", help="Freeze a local audited manifest and smoke subset"
    )
    prep.add_argument("--manifest-id", required=True)
    prep.add_argument("--profile", required=True, type=Path)
    prep.add_argument("--model-path", required=True, type=Path)
    prep.add_argument("--data-root", required=True, type=Path)
    prep.add_argument("--ifeval-source", type=Path)
    prep.add_argument(
        "--benchmarks", type=csv_values, default=["gsm8k", "math500", "ifeval"]
    )
    prep.add_argument("--lane", type=int, default=0)
    replay = sub.add_parser(
        "replay",
        help="Import immutable legacy generations by hash without model execution",
    )
    replay.add_argument("--run-id", required=True)
    replay.add_argument("--manifest-id", required=True)
    replay.add_argument("--legacy-artifacts", required=True, type=Path)
    replay.add_argument("--legacy-scores", type=Path)
    for name in ("smoke", "full"):
        run = sub.add_parser(
            name, help=f"Run {name} generation against explicit fixed resources"
        )
        run.add_argument("--run-id", required=True)
        run.add_argument("--manifest-id", required=True)
        run.add_argument("--backend", required=True, choices=("sglang", "hf"))
        run.add_argument(
            "--variant",
            default="combined",
            choices=("reference", "intra", "inter", "combined", "radix"),
        )
        run.add_argument("--endpoints", type=csv_values, default=[])
        run.add_argument("--concurrency", required=True, type=int)
        run.add_argument("--expected-policy-version")
        run.add_argument("--model-path", type=Path)
        run.add_argument(
            "--gpus",
            help="Exactly one physical GPU ID for direct HF; native uses explicit endpoints",
        )
    resume = sub.add_parser("resume", help="Resume the exact immutable run contract")
    resume.add_argument("--run-id", required=True)
    resume.add_argument("--endpoints", type=csv_values, default=[])
    resume.add_argument("--model-path", type=Path)
    resume.add_argument("--gpus")
    score = sub.add_parser("score", help="CPU-only scoring of committed generations")
    score.add_argument("--run-id", required=True)
    score.add_argument("--score-revision", required=True)
    score.add_argument("--ifeval-source", type=Path)
    preflight = sub.add_parser(
        "preflight", help="CPU-only immutable manifest/run contract inspection"
    )
    preflight.add_argument("--manifest-id", required=True)
    preflight.add_argument("--run-id")
    stat = sub.add_parser("status", help="Read-only run status")
    stat.add_argument("--run-id", required=True)
    stat.add_argument("--score-revision")
    summary = sub.add_parser("summary", help="CPU-only deterministic report")
    summary.add_argument("--run-id", required=True)
    summary.add_argument("--score-revision", required=True)
    summary.add_argument("--require-complete", action="store_true")
    comparison = sub.add_parser(
        "compare", help="CPU-only paired comparison and eligibility audit"
    )
    comparison.add_argument("--reference-run", required=True)
    comparison.add_argument("--candidate-run", required=True)
    comparison.add_argument("--score-revision", required=True)
    cleanup = sub.add_parser(
        "cleanup",
        help="Idempotently record external/direct-worker cleanup; never stops external endpoints",
    )
    cleanup.add_argument("--run-id", required=True)
    estimate = sub.add_parser(
        "estimate", help="Estimate a full run only from an actual smoke report"
    )
    estimate.add_argument("--smoke-run", required=True)
    estimate.add_argument("--target-manifest-id", required=True)
    return result


def emit(value: object) -> None:
    print(
        json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False)
    )


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    store = ArtifactStore(args.artifact_root)
    if args.command == "cpu":
        command = [
            sys.executable,
            "-B",
            "-m",
            "unittest",
            "discover",
            "-s",
            str(ROOT / "test/registered/unit/cdlm_evaluation"),
            "-p",
            "test_*.py",
            "-v",
        ]
        environment = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
        environment.pop("CUDA_VISIBLE_DEVICES", None)
        completed = subprocess.run(command, cwd=ROOT, env=environment)
        return completed.returncode
    if args.command == "prepare":
        emit(
            prepare(
                store=store,
                manifest_id=args.manifest_id,
                profile_path=args.profile,
                model_path=args.model_path,
                data_root=args.data_root,
                benchmarks=args.benchmarks,
                ifeval_source=args.ifeval_source,
                lane=args.lane,
            )
        )
        return 0
    if args.command == "replay":
        emit(
            replay_legacy(
                store=store,
                run_id=args.run_id,
                manifest_id=args.manifest_id,
                legacy_run=args.legacy_artifacts,
                legacy_score_root=args.legacy_scores,
            )
        )
        return 0
    if args.command in {"smoke", "full"}:
        gpus = csv_values(args.gpus) if args.gpus else []
        if args.backend == "hf" and len(gpus) != 1:
            raise RuntimeError("HF direct mode requires exactly one explicit GPU")
        if args.backend == "sglang" and not args.endpoints:
            raise RuntimeError(
                "Native generation requires explicit evaluation-owned or leased endpoints"
            )
        emit(
            run_generation(
                store=store,
                run_id=args.run_id,
                manifest_id=args.manifest_id,
                run_kind=args.command,
                backend_name=args.backend,
                variant=args.variant,
                endpoints=args.endpoints,
                concurrency=args.concurrency,
                expected_policy_version=args.expected_policy_version,
                model_path=args.model_path,
                physical_gpu=gpus[0] if gpus else None,
            )
        )
        return 0
    if args.command == "resume":
        config = store.read_json(store.run_dir(args.run_id) / "config.json")
        endpoints = args.endpoints or config.get("endpoints", [])
        physical_gpu = args.gpus or config.get("physical_gpu")
        emit(
            run_generation(
                store=store,
                run_id=args.run_id,
                manifest_id=config["manifest_id"],
                run_kind=config["run_kind"],
                backend_name=config["backend"],
                variant=config["variant"],
                endpoints=endpoints,
                concurrency=int(config["concurrency_per_replica"]),
                expected_policy_version=config.get("expected_policy_version"),
                model_path=args.model_path or config.get("model_path"),
                physical_gpu=physical_gpu,
            )
        )
        return 0
    if args.command == "score":
        emit(
            score_run(
                store=store,
                run_id=args.run_id,
                score_revision=args.score_revision,
                ifeval_source=args.ifeval_source,
            )
        )
        return 0
    if args.command == "preflight":
        manifest = store.read_json(
            store.manifest_dir(args.manifest_id) / "manifest.json"
        )
        value = {
            "status": "passed_data_preflight",
            "manifest_id": args.manifest_id,
            "manifest_sha256": manifest["manifest_sha256"],
            "expected_counts": manifest["expected_counts"],
            "runtime_preflight": "not_run",
        }
        if args.run_id:
            value["run_status"] = status(store, args.run_id)
        emit(value)
        return 0
    if args.command == "status":
        emit(status(store, args.run_id, args.score_revision))
        return 0
    if args.command == "summary":
        emit(summarize(store, args.run_id, args.score_revision, args.require_complete))
        return 0
    if args.command == "compare":
        emit(
            compare(store, args.reference_run, args.candidate_run, args.score_revision)
        )
        return 0
    if args.command == "cleanup":
        run_dir = store.run_dir(args.run_id)
        receipt_path = run_dir / "resource_receipts.json"
        if receipt_path.is_file():
            receipt = store.read_json(receipt_path)
            if receipt.get("owned_processes"):
                raise RuntimeError(
                    "This generic cleanup refuses owned process receipts; use the exact evaluation server cleanup script"
                )
        value = {
            "schema_version": 1,
            "run_id": args.run_id,
            "status": "passed",
            "external_endpoints_stopped": False,
            "note": "No external endpoint was signaled.",
        }
        store.write_once(run_dir / "cleanup.json", value)
        emit(value)
        return 0
    if args.command == "estimate":
        target = store.read_json(
            store.manifest_dir(args.target_manifest_id) / "manifest.json"
        )
        segments = [
            store.read_json(path)
            for path in sorted(
                (store.run_dir(args.smoke_run) / "timing/segments").glob("*.json")
            )
        ]
        if not segments:
            raise RuntimeError("Smoke estimate requires measured timing segments")
        timing = {
            "generation_window_seconds": sum(
                float(segment["generation_window_seconds"]) for segment in segments
            )
        }
        generated = len(
            list((store.run_dir(args.smoke_run) / "generations").glob("*.json"))
        )
        if generated <= 0:
            raise RuntimeError("Smoke estimate requires actual generated records")
        value = {
            "status": "projection_from_measured_smoke_not_a_benchmark",
            "smoke_run": args.smoke_run,
            "measured_smoke_items": generated,
            "measured_smoke_seconds": timing["generation_window_seconds"],
            "target_items": target["expected_total"],
            "linear_seconds_projection": timing["generation_window_seconds"]
            * target["expected_total"]
            / generated,
            "warning": "Length mix, scheduling, cache, and tail effects can make this projection inaccurate.",
        }
        emit(value)
        return 0
    raise AssertionError(args.command)


if __name__ == "__main__":
    raise SystemExit(main())
