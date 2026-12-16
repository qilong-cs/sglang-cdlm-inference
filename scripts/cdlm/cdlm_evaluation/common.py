"""Versioned schemas, canonical hashing, identities, and scientific profiles."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

SCHEMA_VERSION = 1
SAFE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")


def canonical_bytes(value: Any) -> bytes:
    def validate(item: Any, path: str = "$") -> None:
        if isinstance(item, float) and not math.isfinite(item):
            raise ValueError(f"Non-finite float at {path}")
        if isinstance(item, Mapping):
            for key, nested in item.items():
                if not isinstance(key, str):
                    raise TypeError(f"Non-string key at {path}")
                validate(nested, f"{path}.{key}")
        elif isinstance(item, (list, tuple)):
            for index, nested in enumerate(item):
                validate(nested, f"{path}[{index}]")
        elif item is not None and not isinstance(item, (str, int, float, bool)):
            raise TypeError(
                f"Unsupported canonical type at {path}: {type(item).__name__}"
            )

    validate(value)
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def canonical_hash(value: Any, *, kind: str = "sigma-json-v1") -> str:
    return hashlib.sha256(kind.encode() + b"\0" + canonical_bytes(value)).hexdigest()


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def safe_id(value: str, label: str) -> str:
    if not SAFE_ID.fullmatch(value):
        raise ValueError(f"Invalid {label}: {value!r}")
    return value


def dataclass_dict(value: Any) -> dict[str, Any]:
    return dataclasses.asdict(value)


@dataclass(frozen=True)
class ModelIdentity:
    model_id: str
    revision: str
    weight_manifest_sha256: str | None
    tokenizer_sha256: str
    config_sha256: str
    runtime_source_sha256: str | None = None
    evidence_level: str = "unverified_identity"

    def validate(self) -> None:
        if self.evidence_level not in {
            "fixed_checkpoint_verified",
            "fixed_serving_policy_verified",
            "unverified_identity",
        }:
            raise ValueError("Unsupported model identity evidence level")
        if (
            not self.model_id
            or not self.revision
            or len(self.tokenizer_sha256) != 64
            or len(self.config_sha256) != 64
        ):
            raise ValueError("Incomplete model identity")


@dataclass(frozen=True)
class PolicyIdentity:
    expected_version: str | None
    observed_version: str | None = None
    server_incarnation: str | None = None
    replica_id: str | None = None
    evidence_level: str = "unverified_identity"


@dataclass(frozen=True)
class DatasetItem:
    benchmark: str
    dataset_id: str
    revision: str
    config: str | None
    split: str
    purpose: str
    item_id: str
    row_index: int
    source_row_sha256: str
    prompt_fields: Mapping[str, Any]
    reference: Mapping[str, Any]

    def generation_view(self) -> dict[str, Any]:
        return {
            "benchmark": self.benchmark,
            "item_id": self.item_id,
            "prompt_fields": dict(self.prompt_fields),
        }


@dataclass(frozen=True)
class PromptRecord:
    benchmark: str
    item_id: str
    formatted_text: str
    input_ids: tuple[int, ...]
    template_sha256: str
    tokenizer_sha256: str
    fixture_sha256: str | None
    prompt_sha256: str
    input_ids_sha256: str

    def validate(self) -> None:
        if not self.input_ids or any(
            type(token) is not int or token < 0 for token in self.input_ids
        ):
            raise ValueError("Prompt input_ids must be nonempty nonnegative integers")
        if (
            hashlib.sha256(self.formatted_text.encode("utf-8")).hexdigest()
            != self.prompt_sha256
        ):
            raise ValueError("Prompt text hash mismatch")
        if (
            canonical_hash(list(self.input_ids), kind="sigma-token-ids-v1")
            != self.input_ids_sha256
        ):
            raise ValueError("Prompt token ID hash mismatch")


@dataclass(frozen=True)
class GenerationRequest:
    request_id: str
    benchmark: str
    item_id: str
    prompt_id: str
    input_ids: tuple[int, ...]
    max_new_tokens: int
    seed: int
    scientific_profile: str
    scientific_digest: str
    expected_policy_version: str | None
    lane: int = 0
    sample_index: int = 0
    group_id: str | None = None
    generation_stop_policy: str = "fixed_budget_no_eos_stop_v1"

    def validate(self) -> None:
        safe_id(self.request_id, "request ID")
        if not self.input_ids or self.max_new_tokens <= 0 or self.seed < 0:
            raise ValueError("Invalid generation request")
        if not self.scientific_digest or len(self.scientific_digest) != 64:
            raise ValueError("Invalid scientific digest")

    def to_generation_payload(self) -> dict[str, Any]:
        self.validate()
        return {
            "schema_version": SCHEMA_VERSION,
            "request_id": self.request_id,
            "benchmark": self.benchmark,
            "item_id": self.item_id,
            "prompt_id": self.prompt_id,
            "input_ids": list(self.input_ids),
            "max_new_tokens": self.max_new_tokens,
            "seed": self.seed,
            "scientific_profile": self.scientific_profile,
            "scientific_digest": self.scientific_digest,
            "expected_policy_version": self.expected_policy_version,
            "lane": self.lane,
            "sample_index": self.sample_index,
            "group_id": self.group_id,
            "generation_stop_policy": self.generation_stop_policy,
        }


@dataclass(frozen=True)
class GenerationResult:
    request_id: str
    benchmark: str
    item_id: str
    output_ids: tuple[int, ...]
    raw_text: str
    scored_text: str
    finish_reason: Mapping[str, Any]
    requested_seed: int
    observed_seed: int | None
    replica_id: str
    backend: str
    variant: str
    policy_identity: PolicyIdentity
    latency_seconds: float
    prompt_tokens: int
    cached_tokens: int | None = None
    server_metadata: Mapping[str, Any] = field(default_factory=dict)

    def validate(self, request: GenerationRequest) -> None:
        if self.request_id != request.request_id or self.item_id != request.item_id:
            raise ValueError("Response/request identity mismatch")
        if not self.output_ids or any(
            type(token) is not int or token < 0 for token in self.output_ids
        ):
            raise ValueError(
                "Strict generation requires actual nonempty output token IDs"
            )
        if len(self.output_ids) > request.max_new_tokens:
            raise ValueError("Backend returned more tokens than requested")
        if self.requested_seed != request.seed or (
            self.observed_seed is not None and self.observed_seed != request.seed
        ):
            raise ValueError("Generation seed mismatch")
        if (
            request.expected_policy_version is not None
            and self.policy_identity.observed_version != request.expected_policy_version
        ):
            raise ValueError("Observed policy version mismatch")
        if not math.isfinite(self.latency_seconds) or self.latency_seconds <= 0:
            raise ValueError("Invalid generation latency")


@dataclass(frozen=True)
class AttemptRecord:
    request_id: str
    attempt_id: str
    replica_id: str
    outcome: str
    latency_seconds: float
    error_type: str | None = None
    error_detail: str | None = None
    ambiguous_physical_work: bool = False


@dataclass(frozen=True)
class ScoreResult:
    generation_sha256: str
    benchmark: str
    item_id: str
    scorer_id: str
    scorer_revision: str
    reference_sha256: str
    normalized_text_sha256: str
    status: str
    correct: bool | None
    reward: float | None
    reason: str | None
    details: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ScientificProfile:
    name: str
    model_id: str
    model_revision: str
    sampler: str
    steps: int
    block_length: int
    time_schedule: str
    guidance_scale: float
    score_temp: float
    self_conditioning: str
    final_readout: str
    seed_base: int
    max_total_context_tokens: int
    max_new_tokens: Mapping[str, int]
    generation_stop_policy: str
    scoring_normalization_policy: str
    source_status: str
    seed_derivation: str
    historical_config_sha256: str | None = None

    def validate(self) -> None:
        if self.sampler != "ddim" or self.steps != 32 or self.block_length != 32:
            raise ValueError("Phase 5 supports only audited DDIM-32 profiles")
        if self.time_schedule != "log_snr" or self.final_readout != "argmax":
            raise ValueError("Unsupported scientific profile")
        if set(self.max_new_tokens) != {"gsm8k", "math500", "ifeval"}:
            raise ValueError("Profile must define all three benchmark budgets")
        if self.max_total_context_tokens != 8192:
            raise ValueError(
                "Audited Instruct profile requires 8192 total context tokens"
            )

    @property
    def scientific_digest(self) -> str:
        self.validate()
        return canonical_hash(dataclass_dict(self), kind="sigma-scientific-profile-v1")


def derive_seed(
    profile: ScientificProfile,
    benchmark: str,
    item_id: str,
    *,
    lane: int = 0,
    sample_index: int = 0,
    namespace: str = "historical-v5",
) -> int:
    if profile.seed_derivation == "historical_v5_config_bound":
        if sample_index != 0 or not profile.historical_config_sha256:
            raise ValueError(
                "Historical v5 defines one sample per item and requires its frozen config hash"
            )
        payload = {
            "experiment_id": "sigma3b_instruct_ddim32_three_tasks_lane0_v5",
            "benchmark": benchmark,
            "lane": lane,
            "stable_task_id": item_id,
            "config_sha256": profile.historical_config_sha256,
            "seed_base": profile.seed_base,
        }
        digest = hashlib.sha256(
            json.dumps(
                payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False
            ).encode()
        ).hexdigest()
        return int(digest[:16], 16) & ((1 << 63) - 1)
    if profile.seed_derivation != "common_pairing_v1":
        raise ValueError(f"Unknown seed derivation: {profile.seed_derivation}")
    payload = {
        "version": "sigma-seed-v1",
        "namespace": namespace,
        "seed_base": profile.seed_base,
        "benchmark": benchmark,
        "item_id": item_id,
        "lane": lane,
        "sample_index": sample_index,
        "scientific_profile": profile.name,
        "scientific_digest": profile.scientific_digest,
    }
    return int(canonical_hash(payload, kind="sigma-seed-v1")[:16], 16) & ((1 << 63) - 1)


def load_profile(path: Path) -> ScientificProfile:
    raw = json.loads(path.read_text(encoding="utf-8"))
    profile = ScientificProfile(**raw)
    profile.validate()
    return profile
