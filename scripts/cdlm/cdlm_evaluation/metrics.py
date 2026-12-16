"""Deterministic coverage, accuracy, performance, and paired-comparison reports."""

from __future__ import annotations

import math
import statistics
from collections import defaultdict
from typing import Any, Iterable


def quantile(values: list[float], probability: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = (len(ordered) - 1) * probability
    lower = math.floor(index)
    upper = math.ceil(index)
    if lower == upper:
        return ordered[lower]
    return ordered[lower] * (upper - index) + ordered[upper] * (index - lower)


def aggregate_scores(
    scores: Iterable[dict[str, Any]], expected_counts: dict[str, int]
) -> dict[str, Any]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for score in scores:
        groups[str(score["benchmark"])].append(score)
    result: dict[str, Any] = {}
    for benchmark, expected in expected_counts.items():
        rows = groups.get(benchmark, [])
        resolved = [row for row in rows if row.get("status") == "scored"]
        errors = [row for row in rows if row.get("status") != "scored"]
        entry: dict[str, Any] = {
            "expected": expected,
            "scores_present": len(rows),
            "scores_resolved": len(resolved),
            "unresolved": len(errors),
        }
        if benchmark == "ifeval":
            strict_i = sum(
                int(row.get("details", {}).get("instruction_level_strict_correct", 0))
                for row in resolved
            )
            loose_i = sum(
                int(row.get("details", {}).get("instruction_level_loose_correct", 0))
                for row in resolved
            )
            total_i = sum(
                int(row.get("details", {}).get("instruction_level_loose_total", 0))
                for row in resolved
            )
            strict_p = sum(
                bool(row.get("details", {}).get("prompt_level_strict"))
                for row in resolved
            )
            loose_p = sum(
                bool(row.get("details", {}).get("prompt_level_loose"))
                for row in resolved
            )
            entry["metrics"] = {
                "instruction_strict": {
                    "correct": strict_i,
                    "total": total_i,
                    "accuracy": strict_i / total_i if total_i else None,
                },
                "instruction_loose": {
                    "correct": loose_i,
                    "total": total_i,
                    "accuracy": loose_i / total_i if total_i else None,
                },
                "prompt_strict": {
                    "correct": strict_p,
                    "total": len(resolved),
                    "accuracy": strict_p / len(resolved) if resolved else None,
                },
                "prompt_loose": {
                    "correct": loose_p,
                    "total": len(resolved),
                    "accuracy": loose_p / len(resolved) if resolved else None,
                },
            }
        else:
            correct = sum(row.get("correct") is True for row in resolved)
            entry["metrics"] = {
                "primary": {
                    "correct": correct,
                    "total": len(resolved),
                    "accuracy": correct / len(resolved) if resolved else None,
                }
            }
        result[benchmark] = entry
    return result


def performance(
    generations: list[dict[str, Any]],
    generation_window_seconds: float | None,
    allocated_gpus: int | None,
) -> dict[str, Any]:
    latencies = [
        float(row["latency_seconds"])
        for row in generations
        if row.get("latency_seconds") is not None
    ]
    raw_tokens = sum(len(row.get("output_ids", [])) for row in generations)
    gpu_hours = None
    if generation_window_seconds and allocated_gpus:
        gpu_hours = generation_window_seconds * allocated_gpus / 3600.0
    return {
        "unique_generations": len(generations),
        "raw_returned_output_tokens": raw_tokens,
        "generation_window_seconds": generation_window_seconds,
        "allocated_gpus": allocated_gpus,
        "generation_window_gpu_hours": gpu_hours,
        "cluster_output_tokens_per_second": raw_tokens / generation_window_seconds
        if generation_window_seconds
        else None,
        "output_tokens_per_gpu_equivalent_second": raw_tokens / (gpu_hours * 3600)
        if gpu_hours
        else None,
        "samples_per_gpu_hour": len(generations) / gpu_hours if gpu_hours else None,
        "latency_seconds": {
            "count": len(latencies),
            "mean": statistics.fmean(latencies) if latencies else None,
            "p50": quantile(latencies, 0.5),
            "p95": quantile(latencies, 0.95),
        },
        "cached_tokens_total": sum(
            int(row.get("cached_tokens") or 0) for row in generations
        ),
    }


def comparison_eligibility(
    reference: dict[str, Any], candidate: dict[str, Any]
) -> tuple[str, list[str]]:
    reasons = []
    for field in ("manifest_sha256", "scientific_digest", "score_revision"):
        if reference.get(field) != candidate.get(field):
            reasons.append(f"different_{field}")
    if reasons:
        return "ineligible", reasons
    ref_model = reference.get("model_identity", {})
    cand_model = candidate.get("model_identity", {})
    if ref_model == cand_model:
        if reference.get("backend") == candidate.get("backend"):
            return "same_policy_scaling_comparison", []
        return "same_weight_backend_comparison", []
    return "checkpoint_quality_comparison", ["weights_intentionally_differ"]


def paired_counts(
    reference_scores: list[dict[str, Any]], candidate_scores: list[dict[str, Any]]
) -> dict[str, Any]:
    left = {
        (row["benchmark"], row["item_id"]): row
        for row in reference_scores
        if row.get("status") == "scored" and isinstance(row.get("correct"), bool)
    }
    right = {
        (row["benchmark"], row["item_id"]): row
        for row in candidate_scores
        if row.get("status") == "scored" and isinstance(row.get("correct"), bool)
    }
    keys = sorted(set(left) & set(right))
    return {
        "paired_items": len(keys),
        "both_correct": sum(
            left[key]["correct"] and right[key]["correct"] for key in keys
        ),
        "both_incorrect": sum(
            not left[key]["correct"] and not right[key]["correct"] for key in keys
        ),
        "reference_correct_candidate_incorrect": sum(
            left[key]["correct"] and not right[key]["correct"] for key in keys
        ),
        "reference_incorrect_candidate_correct": sum(
            not left[key]["correct"] and right[key]["correct"] for key in keys
        ),
    }
