"""Offline benchmark registry, pinned readers, prompt construction, and manifests."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .common import (
    DatasetItem,
    PromptRecord,
    ScientificProfile,
    canonical_hash,
    derive_seed,
    sha256_file,
)


@dataclass(frozen=True)
class BenchmarkSpec:
    name: str
    dataset_id: str
    revision: str
    config: str | None
    split: str
    expected_count: int
    prompt_field: str
    reference_fields: tuple[str, ...]
    primary_metric: str
    max_new_tokens: int


BENCHMARKS = {
    "gsm8k": BenchmarkSpec(
        "gsm8k",
        "openai/gsm8k",
        "740312add88f781978c0658806c59bc2815b9866",
        "main",
        "test",
        1319,
        "question",
        ("answer",),
        "final_answer_accuracy",
        1024,
    ),
    "math500": BenchmarkSpec(
        "math500",
        "HuggingFaceH4/MATH-500",
        "6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be",
        None,
        "test",
        500,
        "problem",
        ("solution", "answer"),
        "final_boxed_mathematical_equivalence",
        4096,
    ),
    "ifeval": BenchmarkSpec(
        "ifeval",
        "google/IFEval",
        "966cd89545d6b6acfd7638bc708b98261ca58e84",
        None,
        "train",
        541,
        "prompt",
        ("instruction_id_list", "kwargs"),
        "instruction_level_loose_accuracy",
        2560,
    ),
}


def _jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for number, line in enumerate(handle, 1):
            if line.strip():
                value = json.loads(line)
                if not isinstance(value, dict):
                    raise ValueError(f"Expected object at {path}:{number}")
                rows.append(value)
    return rows


def _historical_paths(root: Path) -> dict[str, Path]:
    frozen = root / "datasets/frozen_v1"
    return {
        "gsm8k": frozen / "hf/gsm8k/main/test-00000-of-00001.parquet",
        "gsm8k_train": frozen / "hf/gsm8k/main/train-00000-of-00001.parquet",
        "math500": frozen / "hf/math500/test.jsonl",
        "ifeval": frozen / "hf/ifeval_data/ifeval_input_data.jsonl",
    }


def _portable_paths(root: Path) -> dict[str, Path]:
    return {
        "gsm8k": root / "gsm8k/test.jsonl",
        "gsm8k_train": root / "gsm8k/train.jsonl",
        "math500": root / "math500/test.jsonl",
        "ifeval": root / "ifeval/train.jsonl",
    }


def load_rows(data_root: Path, benchmark: str) -> list[dict[str, Any]]:
    if benchmark not in BENCHMARKS:
        raise ValueError(f"Unknown benchmark: {benchmark}")
    portable = _portable_paths(data_root)[benchmark]
    historical = _historical_paths(data_root)[benchmark]
    path = portable if portable.is_file() else historical
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing pinned local {benchmark} data; checked {portable} and {historical}"
        )
    if path.suffix == ".parquet":
        try:
            import pyarrow.parquet as pq
        except ImportError as exc:
            raise RuntimeError(
                "Reading the pinned GSM8K parquet requires pyarrow"
            ) from exc
        rows = pq.read_table(path).to_pylist()
    else:
        rows = _jsonl(path)
    spec = BENCHMARKS[benchmark]
    if len(rows) != spec.expected_count:
        raise RuntimeError(
            f"{benchmark} count mismatch: {len(rows)} != {spec.expected_count}"
        )
    return rows


def load_gsm8k_fixture(data_root: Path) -> list[dict[str, Any]]:
    portable = _portable_paths(data_root)["gsm8k_train"]
    historical = _historical_paths(data_root)["gsm8k_train"]
    path = portable if portable.is_file() else historical
    if not path.is_file():
        raise FileNotFoundError("Missing pinned GSM8K train fixture source")
    if path.suffix == ".parquet":
        try:
            import pyarrow.parquet as pq
        except ImportError as exc:
            raise RuntimeError("Reading the GSM8K fixture requires pyarrow") from exc
        rows = pq.read_table(path).to_pylist()
    else:
        rows = _jsonl(path)
    if len(rows) < 8:
        raise RuntimeError("GSM8K fixture source has fewer than eight rows")
    return rows[:8]


def stable_item_id(benchmark: str, row: dict[str, Any], index: int) -> str:
    if benchmark == "gsm8k":
        return f"gsm8k_test/{index:06d}"
    if benchmark == "math500":
        return str(row.get("unique_id", ""))
    return str(row.get("key", ""))


def dataset_items(data_root: Path, benchmarks: Iterable[str]) -> list[DatasetItem]:
    items: list[DatasetItem] = []
    for benchmark in benchmarks:
        spec = BENCHMARKS[benchmark]
        for index, row in enumerate(load_rows(data_root, benchmark)):
            item_id = stable_item_id(benchmark, row, index)
            if not item_id:
                raise RuntimeError(f"Empty stable ID for {benchmark} row {index}")
            prompt_fields = {spec.prompt_field: row[spec.prompt_field]}
            reference = {name: row[name] for name in spec.reference_fields}
            items.append(
                DatasetItem(
                    benchmark=benchmark,
                    dataset_id=spec.dataset_id,
                    revision=spec.revision,
                    config=spec.config,
                    split=spec.split,
                    purpose="held_out_evaluation",
                    item_id=item_id,
                    row_index=index,
                    source_row_sha256=canonical_hash(row, kind="sigma-source-row-v1"),
                    prompt_fields=prompt_fields,
                    reference=reference,
                )
            )
    keys = [(item.benchmark, item.item_id) for item in items]
    if len(keys) != len(set(keys)):
        raise RuntimeError("Duplicate benchmark item IDs")
    return items


def messages_for(
    item: DatasetItem, gsm8k_fixture: list[dict[str, Any]]
) -> list[dict[str, str]]:
    messages = [{"role": "system", "content": ""}]
    if item.benchmark == "gsm8k":
        for row in gsm8k_fixture:
            messages.extend(
                (
                    {"role": "user", "content": str(row["question"])},
                    {"role": "assistant", "content": str(row["answer"])},
                )
            )
    prompt = next(iter(item.prompt_fields.values()))
    messages.append({"role": "user", "content": str(prompt)})
    return messages


def build_prompt(
    tokenizer: Any,
    item: DatasetItem,
    fixture: list[dict[str, Any]],
    tokenizer_sha256: str,
) -> PromptRecord:
    messages = messages_for(item, fixture)
    rendered = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    direct = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=False,
        return_dict=True,
    )
    input_ids = direct["input_ids"] if isinstance(direct, Mapping) else direct
    rendered_ids = tokenizer(rendered, add_special_tokens=False)["input_ids"]
    if list(input_ids) != list(rendered_ids):
        raise RuntimeError(
            f"Direct/rendered tokenization mismatch for {item.benchmark}/{item.item_id}"
        )
    template = getattr(tokenizer, "chat_template", None)
    if not isinstance(template, str) or not template:
        raise RuntimeError("Pinned tokenizer has no chat template")
    fixture_hash = (
        canonical_hash(fixture, kind="sigma-gsm8k-fixture-v1")
        if item.benchmark == "gsm8k"
        else None
    )
    record = PromptRecord(
        benchmark=item.benchmark,
        item_id=item.item_id,
        formatted_text=rendered,
        input_ids=tuple(int(value) for value in input_ids),
        template_sha256=__import__("hashlib").sha256(template.encode()).hexdigest(),
        tokenizer_sha256=tokenizer_sha256,
        fixture_sha256=fixture_hash,
        prompt_sha256=__import__("hashlib").sha256(rendered.encode()).hexdigest(),
        input_ids_sha256=canonical_hash(list(input_ids), kind="sigma-token-ids-v1"),
    )
    record.validate()
    return record


def load_historical_prompt_records(
    data_root: Path,
    items: list[DatasetItem],
    profile: ScientificProfile,
    tokenizer_sha256: str,
) -> tuple[list[PromptRecord], dict[str, Any]]:
    """Load and verify the exact frozen DDIM-32 V5 prompt and plan artifacts."""

    prompt_manifest_path = data_root / "manifests/ddim32_v5_prompt_manifest.json"
    prompts_path = data_root / "prompts/ddim32_v5/prompts.jsonl"
    plan_path = data_root / "prompts/ddim32_v5/generation_plan.jsonl"
    for required in (prompt_manifest_path, prompts_path, plan_path):
        if not required.is_file():
            raise FileNotFoundError(
                f"Historical profile requires frozen V5 artifact: {required}"
            )
    prompt_manifest = json.loads(prompt_manifest_path.read_text(encoding="utf-8"))
    if not isinstance(prompt_manifest, dict):
        raise RuntimeError("Historical prompt manifest is not a JSON object")
    expected = {
        prompts_path: prompt_manifest.get("prompts_sha256"),
        plan_path: prompt_manifest.get("generation_plan_sha256"),
    }
    for artifact, expected_sha256 in expected.items():
        actual = sha256_file(artifact)
        if actual != expected_sha256:
            raise RuntimeError(
                f"Frozen historical artifact hash mismatch: {artifact}: "
                f"{actual} != {expected_sha256}"
            )
    if prompt_manifest.get("config_sha256") != profile.historical_config_sha256:
        raise RuntimeError("Historical prompt/config identity mismatch")

    prompt_rows = _jsonl(prompts_path)
    plan_rows = _jsonl(plan_path)
    prompt_by_key = {
        (str(row["benchmark"]), str(row["task_id"])): row for row in prompt_rows
    }
    plan_by_key = {
        (str(row["benchmark"]), str(row["task_id"])): row for row in plan_rows
    }
    if len(prompt_by_key) != len(prompt_rows) or len(plan_by_key) != len(plan_rows):
        raise RuntimeError(
            "Frozen historical prompts or plan contain duplicate task IDs"
        )

    records: list[PromptRecord] = []
    selected_keys = {(item.benchmark, item.item_id) for item in items}
    if not selected_keys.issubset(prompt_by_key) or not selected_keys.issubset(
        plan_by_key
    ):
        raise RuntimeError(
            "Frozen historical prompts do not cover the selected dataset"
        )
    for item in items:
        key = (item.benchmark, item.item_id)
        row = prompt_by_key[key]
        plan = plan_by_key[key]
        rendered = row.get("formatted_prompt")
        input_ids = row.get("input_ids")
        if not isinstance(rendered, str) or not rendered:
            raise RuntimeError(f"Invalid frozen prompt text for {key}")
        if not isinstance(input_ids, list) or not input_ids:
            raise RuntimeError(f"Invalid frozen prompt token IDs for {key}")
        if any(type(value) is not int or value < 0 for value in input_ids):
            raise RuntimeError(f"Invalid frozen prompt token ID for {key}")
        prompt_sha256 = hashlib.sha256(rendered.encode("utf-8")).hexdigest()
        if prompt_sha256 != row.get("formatted_prompt_sha256"):
            raise RuntimeError(f"Frozen prompt text hash mismatch for {key}")
        budget = int(profile.max_new_tokens[item.benchmark])
        if int(row.get("max_new_tokens", -1)) != budget:
            raise RuntimeError(f"Frozen prompt budget mismatch for {key}")
        if len(input_ids) + budget > profile.max_total_context_tokens:
            raise RuntimeError(f"Frozen prompt context overflow for {key}")
        expected_seed = derive_seed(profile, item.benchmark, item.item_id)
        if int(plan.get("seed", -1)) != expected_seed:
            raise RuntimeError(f"Frozen generation seed mismatch for {key}")
        if int(plan.get("max_new_tokens", -1)) != budget:
            raise RuntimeError(f"Frozen generation-plan budget mismatch for {key}")
        record = PromptRecord(
            benchmark=item.benchmark,
            item_id=item.item_id,
            formatted_text=rendered,
            input_ids=tuple(input_ids),
            template_sha256=str(row["chat_template_sha256"]),
            tokenizer_sha256=tokenizer_sha256,
            fixture_sha256=(
                str(prompt_manifest["gsm8k_fixture_sha256"])
                if item.benchmark == "gsm8k"
                else None
            ),
            prompt_sha256=prompt_sha256,
            input_ids_sha256=canonical_hash(
                input_ids,
                kind="sigma-token-ids-v1",
            ),
        )
        record.validate()
        records.append(record)

    receipt = {
        "schema_version": 1,
        "status": "verified_from_artifact",
        "prompt_manifest_path": str(prompt_manifest_path.resolve()),
        "prompt_manifest_sha256": sha256_file(prompt_manifest_path),
        "prompts_path": str(prompts_path.resolve()),
        "prompts_sha256": expected[prompts_path],
        "generation_plan_path": str(plan_path.resolve()),
        "generation_plan_sha256": expected[plan_path],
        "chat_template_sha256": prompt_manifest.get("chat_template_sha256"),
        "gsm8k_fixture_sha256": prompt_manifest.get("gsm8k_fixture_sha256"),
        "selected_records": len(records),
        "frozen_total_records": int(prompt_manifest.get("total_count", -1)),
    }
    return records, receipt


def logical_key(benchmark: str, item_id: str, lane: int, sample_index: int) -> str:
    return canonical_hash(
        {
            "benchmark": benchmark,
            "item_id": item_id,
            "lane": lane,
            "sample_index": sample_index,
        },
        kind="sigma-logical-key-v1",
    )


def make_manifest(
    profile: ScientificProfile,
    items: list[DatasetItem],
    prompts: list[PromptRecord],
    *,
    manifest_id: str,
    model_identity: dict[str, Any],
    lane: int = 0,
) -> dict[str, Any]:
    prompt_map = {(p.benchmark, p.item_id): p for p in prompts}
    entries = []
    for item in items:
        prompt = prompt_map[(item.benchmark, item.item_id)]
        budget = int(profile.max_new_tokens[item.benchmark])
        if len(prompt.input_ids) + budget > profile.max_total_context_tokens:
            raise RuntimeError(f"Context overflow for {item.benchmark}/{item.item_id}")
        entries.append(
            {
                "benchmark": item.benchmark,
                "item_id": item.item_id,
                "prompt_id": canonical_hash(
                    {
                        "benchmark": item.benchmark,
                        "item_id": item.item_id,
                        "prompt_sha256": prompt.prompt_sha256,
                    },
                    kind="sigma-prompt-id-v1",
                ),
                "logical_key": logical_key(item.benchmark, item.item_id, lane, 0),
                "max_new_tokens": budget,
                "seed": derive_seed(profile, item.benchmark, item.item_id, lane=lane),
                "source_row_sha256": item.source_row_sha256,
                "prompt_record_sha256": canonical_hash(
                    {**prompt.__dict__, "input_ids": list(prompt.input_ids)},
                    kind="sigma-prompt-record-v1",
                ),
                "reference_sha256": canonical_hash(
                    dict(item.reference), kind="sigma-reference-v1"
                ),
            }
        )
    body = {
        "schema_version": 1,
        "manifest_id": manifest_id,
        "profile": profile.name,
        "scientific_profile_contract": {
            **profile.__dict__,
            "max_new_tokens": dict(profile.max_new_tokens),
        },
        "scientific_digest": profile.scientific_digest,
        "model_identity": model_identity,
        "lane": lane,
        "benchmarks": sorted({item.benchmark for item in items}),
        "expected_counts": {
            name: sum(item.benchmark == name for item in items)
            for name in sorted({item.benchmark for item in items})
        },
        "expected_total": len(items),
        "entries": entries,
    }
    return {**body, "manifest_sha256": canonical_hash(body, kind="sigma-manifest-v1")}
