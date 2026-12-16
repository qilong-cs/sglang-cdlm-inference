"""Generation backend protocol plus native SGLang and direct HF Sigma adapters."""

from __future__ import annotations

import json
import math
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from .common import GenerationRequest, GenerationResult, ModelIdentity, PolicyIdentity


@dataclass(frozen=True)
class BackendCapabilities:
    name: str
    raw_output_ids: bool
    per_request_seed: bool
    policy_version_guard: bool
    max_in_flight: int
    fixed_budget: bool


class GenerationBackend(Protocol):
    replica_id: str

    def capabilities(self) -> BackendCapabilities: ...
    def verify_identity(self, expected: ModelIdentity) -> dict[str, Any]: ...
    def generate(self, request: GenerationRequest) -> GenerationResult: ...


def _http_value(url: str, payload: dict[str, Any] | None, timeout: float) -> Any:
    body = (
        None if payload is None else json.dumps(payload, separators=(",", ":")).encode()
    )
    request = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="GET" if payload is None else "POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            value = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read(4096).decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code} from {url}: {detail}") from exc
    return value


def _http_health(url: str, timeout: float) -> dict[str, Any]:
    """Require a successful health response without assuming a body format."""

    request = urllib.request.Request(url, method="GET")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            response.read()
            return {
                "status_code": int(response.status),
                "content_type": response.headers.get("Content-Type"),
            }
    except urllib.error.HTTPError as exc:
        detail = exc.read(4096).decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code} from {url}: {detail}") from exc


def _http_json(
    url: str, payload: dict[str, Any] | None, timeout: float
) -> dict[str, Any]:
    value = _http_value(url, payload, timeout)
    if not isinstance(value, dict):
        raise RuntimeError(f"Expected JSON object from {url}")
    return value


class SGLangBackend:
    def __init__(
        self,
        endpoint: str,
        replica_id: str,
        variant: str,
        expected_policy_version: str | None,
        expected_model_path: Path | None = None,
        timeout: float = 7200.0,
    ):
        self.endpoint = endpoint.rstrip("/")
        self.replica_id = replica_id
        self.variant = variant
        self.expected_policy_version = expected_policy_version
        self.expected_model_path = (
            expected_model_path.resolve() if expected_model_path is not None else None
        )
        self.timeout = timeout

    def capabilities(self) -> BackendCapabilities:
        capacity = 1 if self.variant in {"reference", "intra"} else 8
        return BackendCapabilities("sglang", True, True, True, capacity, True)

    def verify_identity(self, expected: ModelIdentity) -> dict[str, Any]:
        health = _http_health(self.endpoint + "/health", 30.0)
        try:
            info = _http_json(self.endpoint + "/model_info", None, 30.0)
        except Exception:
            info = {}
        reported_path = str(info.get("model_path", info.get("model", "")))
        if self.expected_model_path is not None:
            if (
                not reported_path
                or Path(reported_path).resolve() != self.expected_model_path
            ):
                raise RuntimeError(
                    "Endpoint model path mismatch: "
                    f"expected {self.expected_model_path}, got {reported_path!r}"
                )
        elif (
            reported_path
            and expected.model_id not in reported_path
            and expected.revision not in reported_path
        ):
            raise RuntimeError(f"Endpoint model identity mismatch: {reported_path}")
        reported_version = info.get("weight_version")
        if (
            self.expected_policy_version is not None
            and reported_version != self.expected_policy_version
        ):
            raise RuntimeError(
                "Endpoint policy version mismatch: "
                f"expected {self.expected_policy_version!r}, got {reported_version!r}"
            )
        return {
            "health": health,
            "model_info": info,
            "identity_status": "fixed_serving_policy_verified"
            if self.expected_policy_version
            else "unverified_identity",
        }

    def generate(self, request: GenerationRequest) -> GenerationResult:
        payload: dict[str, Any] = {
            "rid": request.request_id,
            "input_ids": list(request.input_ids),
            "sampling_params": {
                "max_new_tokens": request.max_new_tokens,
                "sampling_seed": request.seed,
                "ignore_eos": request.generation_stop_policy
                == "fixed_budget_no_eos_stop_v1",
                "temperature": 0.0,
            },
        }
        if request.expected_policy_version is not None:
            payload["expected_weight_version"] = request.expected_policy_version
        started = time.monotonic()
        response = _http_json(self.endpoint + "/generate", payload, self.timeout)
        elapsed = time.monotonic() - started
        output_ids = response.get("output_ids")
        meta = response.get("meta_info")
        if not isinstance(output_ids, list) or not all(
            type(value) is int for value in output_ids
        ):
            raise RuntimeError("Native response lacks actual output_ids")
        if not isinstance(meta, dict):
            raise RuntimeError("Native response lacks meta_info")
        if meta.get("id") != request.request_id:
            raise RuntimeError("Native response request ID mismatch")
        observed_seed = meta.get("seed")
        if type(observed_seed) is not int or observed_seed != request.seed:
            raise RuntimeError("Native response sampling seed mismatch")
        result = GenerationResult(
            request_id=request.request_id,
            benchmark=request.benchmark,
            item_id=request.item_id,
            output_ids=tuple(output_ids),
            raw_text=str(response.get("text", "")),
            scored_text=str(response.get("text", "")).strip(),
            finish_reason=meta.get("finish_reason")
            if isinstance(meta.get("finish_reason"), dict)
            else {"type": meta.get("finish_reason")},
            requested_seed=request.seed,
            observed_seed=observed_seed,
            replica_id=self.replica_id,
            backend="sglang",
            variant=self.variant,
            policy_identity=PolicyIdentity(
                request.expected_policy_version,
                meta.get("weight_version"),
                meta.get("server_incarnation"),
                self.replica_id,
                "fixed_serving_policy_verified"
                if request.expected_policy_version
                else "unverified_identity",
            ),
            latency_seconds=elapsed,
            prompt_tokens=int(meta.get("prompt_tokens", len(request.input_ids))),
            cached_tokens=int(meta["cached_tokens"])
            if meta.get("cached_tokens") is not None
            else None,
            server_metadata=meta,
        )
        result.validate(request)
        if (
            request.generation_stop_policy == "fixed_budget_no_eos_stop_v1"
            and len(output_ids) != request.max_new_tokens
        ):
            raise RuntimeError("Fixed-budget native response was clipped")
        return result


class HFBackend:
    """One-process, one-GPU historical HF adapter; model loading is lazy."""

    def __init__(
        self,
        model_path: Path,
        replica_id: str,
        model_identity: ModelIdentity,
        physical_gpu: str,
    ):
        self.model_path = model_path.resolve()
        self.replica_id = replica_id
        self.model_identity = model_identity
        self.physical_gpu = physical_gpu
        self._runtime: tuple[Any, Any, Any] | None = None
        self._compatibility_receipt: dict[str, Any] | None = None

    def capabilities(self) -> BackendCapabilities:
        return BackendCapabilities("hf", True, True, False, 1, True)

    def verify_identity(self, expected: ModelIdentity) -> dict[str, Any]:
        if expected != self.model_identity:
            raise RuntimeError(
                "HF expected identity differs from the frozen worker identity"
            )
        if not self.model_path.is_dir():
            raise FileNotFoundError(f"HF model snapshot is missing: {self.model_path}")
        return {
            "identity_status": "fixed_checkpoint_verified",
            "model_path": str(self.model_path),
            "replica_id": self.replica_id,
        }

    def _load(self) -> tuple[Any, Any, Any]:
        if self._runtime is not None:
            return self._runtime
        import torch
        from transformers import AutoConfig, AutoModel, AutoTokenizer

        from .hf_compat import (
            SCHEDULE_CONFIG_OVERLAY,
            rebuild_runtime_rope,
            verify_rope_contract,
            verify_schedule_overlay,
        )

        visible = os.environ.get("CUDA_VISIBLE_DEVICES")
        if visible != self.physical_gpu or "," in visible:
            raise RuntimeError(
                "HF worker requires one CUDA_VISIBLE_DEVICES value matching --gpus"
            )
        if os.environ.get("NCCL_P2P_DISABLE") != "1":
            raise RuntimeError("Direct HF requires NCCL_P2P_DISABLE=1")
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise RuntimeError("HF worker requires exactly one visible CUDA device")
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError("HF worker requires BF16-capable CUDA hardware")
        schedule_receipt = verify_schedule_overlay(self.model_path)
        verify_rope_contract(self.model_path)
        tokenizer = AutoTokenizer.from_pretrained(
            str(self.model_path),
            trust_remote_code=True,
            local_files_only=True,
        )
        config = AutoConfig.from_pretrained(
            str(self.model_path),
            trust_remote_code=True,
            local_files_only=True,
        )
        for field, value in SCHEDULE_CONFIG_OVERLAY.items():
            setattr(config, field, value)
        model, loading = AutoModel.from_pretrained(
            str(self.model_path),
            trust_remote_code=True,
            local_files_only=True,
            config=config,
            output_loading_info=True,
            dtype=torch.bfloat16,
        )
        errors = {
            key: loading.get(key)
            for key in (
                "missing_keys",
                "unexpected_keys",
                "mismatched_keys",
                "error_msgs",
            )
            if loading.get(key)
        }
        if errors:
            raise RuntimeError(f"Checkpoint loading was not exact: {errors}")
        model = model.cuda().to(torch.bfloat16).eval()
        rope_receipt = rebuild_runtime_rope(model, torch)
        if type(model.noise_schedule).__name__ != "NLCDBernsteinNoiseSchedule":
            raise RuntimeError(
                "Runtime noise schedule is not the audited Bernstein class"
            )
        if type(model.gamma_bounds).__name__ != "NLCDProjectedGammaBounds":
            raise RuntimeError(
                "Runtime gamma bounds are not the audited projected class"
            )
        if sorted({str(parameter.device) for parameter in model.parameters()}) != [
            "cuda:0"
        ]:
            raise RuntimeError("Model parameters are not all on logical cuda:0")
        self._compatibility_receipt = {
            "schedule_overlay": schedule_receipt,
            "rope_rebuild": rope_receipt,
        }
        self._runtime = (torch, tokenizer, model)
        return self._runtime

    def generate(self, request: GenerationRequest) -> GenerationResult:
        if request.generation_stop_policy != "fixed_budget_no_eos_stop_v1":
            raise RuntimeError(
                "Direct HF currently supports only the audited fixed-budget profile"
            )
        torch, tokenizer, model = self._load()
        device = torch.device("cuda:0")
        input_ids = torch.tensor([request.input_ids], dtype=torch.long, device=device)
        mask = torch.ones_like(input_ids)
        generator = torch.Generator(device=device).manual_seed(request.seed)
        torch.manual_seed(request.seed)
        torch.cuda.manual_seed_all(request.seed)
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
        started = time.monotonic()
        with torch.inference_mode():
            output, observed_nfe = model.generate(
                input_ids=input_ids,
                attention_mask=mask,
                max_new_tokens=request.max_new_tokens,
                sampler="ddim",
                steps=32,
                block_length=32,
                time_schedule="log_snr",
                guidance_scale=3.0,
                score_temp=0.3,
                last_step_sampling="argmax",
                generator=generator,
            )
        torch.cuda.synchronize(device)
        elapsed = time.monotonic() - started
        if (
            output.ndim != 2
            or output.shape[0] != 1
            or not torch.equal(output[0, : input_ids.shape[1]], input_ids[0])
        ):
            raise RuntimeError("HF output does not preserve the exact prompt prefix")
        completion = tuple(
            int(x) for x in output[0, input_ids.shape[1] :].cpu().tolist()
        )
        if len(completion) != request.max_new_tokens:
            raise RuntimeError("HF fixed-budget completion was clipped")
        nominal_nfe = math.ceil(len(completion) / 32) * 33
        expected_observed_nfe = nominal_nfe * 2
        if int(observed_nfe) != expected_observed_nfe:
            raise RuntimeError(
                f"Observed NFE mismatch: {observed_nfe} != {expected_observed_nfe}"
            )
        raw = tokenizer.decode(completion, skip_special_tokens=False)
        scored = tokenizer.decode(completion, skip_special_tokens=True).strip()
        result = GenerationResult(
            request_id=request.request_id,
            benchmark=request.benchmark,
            item_id=request.item_id,
            output_ids=completion,
            raw_text=raw,
            scored_text=scored,
            finish_reason={"type": "length", "length": len(completion)},
            requested_seed=request.seed,
            observed_seed=request.seed,
            replica_id=self.replica_id,
            backend="hf",
            variant="historical_reference",
            policy_identity=PolicyIdentity(
                None,
                None,
                self.replica_id,
                self.replica_id,
                "fixed_checkpoint_verified",
            ),
            latency_seconds=elapsed,
            prompt_tokens=len(request.input_ids),
            cached_tokens=None,
            server_metadata={
                "observed_nfe": int(observed_nfe),
                "nominal_nfe": nominal_nfe,
                "cfg_forward_multiplier": 2,
                "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
                "peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
                "compatibility": self._compatibility_receipt,
            },
        )
        result.validate(request)
        return result
