"""Audited Sigma-3B-Instruct compatibility checks for the direct HF backend.

This is a minimal migration of the schedule-overlay and non-persistent RoPE
contracts from the historical DDIM-32 reproduction. It does not modify the
checkpoint on disk.
"""

from __future__ import annotations

import hashlib
import json
import struct
from pathlib import Path
from typing import Any

SCHEDULE_CONFIG_OVERLAY = {
    "schedule_parameterization": "projected_bernstein",
    "schedule_degree": 32,
}
SCHEDULE_OVERLAY_SOURCE_REVISION = "72abdaf0fe0fdf1b3b65dcf9f595b987b9d2625f"
EXPECTED_SCHEDULE_TENSORS = {
    "noise_schedule.increment_values": {"dtype": "F32", "shape": [32]},
    "gamma_bounds.endpoint_values": {"dtype": "F32", "shape": [2]},
}
EXPECTED_ROPE_CONFIG = {
    "max_position_embeddings": 8192,
    "head_dim": 128,
    "rope_parameters": {
        "rope_type": "yarn",
        "type": "yarn",
        "rope_theta": 1000000.0,
        "factor": 16.0,
        "original_max_position_embeddings": 16384,
        "beta_fast": 32.0,
        "beta_slow": 1.0,
        "mscale": 1.0,
        "mscale_all_dim": 1.0,
        "llama_4_scaling_beta": 0.1,
    },
}


def _object(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise RuntimeError(f"Expected a JSON object: {path}")
    return value


def verify_schedule_overlay(snapshot: Path) -> dict[str, Any]:
    raw = _object(snapshot / "config.json")
    present = sorted(set(raw) & set(SCHEDULE_CONFIG_OVERLAY))
    if present:
        raise RuntimeError(
            "Pinned schedule overlay is no longer applicable; fields already "
            f"exist in config.json: {present}"
        )
    weight_map = _object(snapshot / "model.safetensors.index.json").get("weight_map")
    if not isinstance(weight_map, dict):
        raise RuntimeError("Checkpoint index has no weight_map")
    observed: dict[str, Any] = {}
    for name, expected in EXPECTED_SCHEDULE_TENSORS.items():
        shard = weight_map.get(name)
        if not isinstance(shard, str):
            raise RuntimeError(f"Checkpoint tensor is missing: {name}")
        with (snapshot / shard).open("rb") as handle:
            length_bytes = handle.read(8)
            if len(length_bytes) != 8:
                raise RuntimeError(f"Invalid safetensors header: {shard}")
            header = json.loads(handle.read(struct.unpack("<Q", length_bytes)[0]))
        metadata = header.get(name)
        actual = (
            {"dtype": metadata.get("dtype"), "shape": metadata.get("shape")}
            if isinstance(metadata, dict)
            else None
        )
        if actual != expected:
            raise RuntimeError(
                f"Schedule tensor contract changed for {name}: "
                f"expected={expected}, actual={actual}"
            )
        observed[name] = {**actual, "shard": shard}
    overlay_hash = hashlib.sha256(
        json.dumps(
            SCHEDULE_CONFIG_OVERLAY,
            sort_keys=True,
            separators=(",", ":"),
        ).encode()
    ).hexdigest()
    return {
        "overlay": dict(SCHEDULE_CONFIG_OVERLAY),
        "overlay_canonical_json_sha256": overlay_hash,
        "source_revision": SCHEDULE_OVERLAY_SOURCE_REVISION,
        "checkpoint_tensors": observed,
        "original_snapshot_modified": False,
    }


def verify_rope_contract(snapshot: Path) -> None:
    raw = _object(snapshot / "config.json")
    observed = {
        "max_position_embeddings": raw.get("max_position_embeddings"),
        "head_dim": raw.get("head_dim"),
        "rope_parameters": raw.get("rope_parameters"),
    }
    if observed != EXPECTED_ROPE_CONFIG:
        raise RuntimeError(
            "Pinned RoPE reconstruction contract changed: "
            f"expected={EXPECTED_ROPE_CONFIG}, actual={observed}"
        )


def rebuild_runtime_rope(model: Any, torch: Any) -> dict[str, Any]:
    original = model.encoder.rotary_emb
    if "inv_freq" not in getattr(original, "_non_persistent_buffers_set", set()):
        raise RuntimeError(
            "Refusing to replace inv_freq because it is no longer "
            "a non-persistent buffer"
        )
    rebuilt = type(original)(model.config)
    expected_shape = [int(model.config.head_dim) // 2]
    if list(rebuilt.inv_freq.shape) != expected_shape:
        raise RuntimeError("Fresh RoPE buffer has an unexpected shape")
    if not bool(torch.isfinite(rebuilt.inv_freq).all().item()):
        raise RuntimeError("Fresh RoPE buffer is non-finite")
    device = next(model.parameters()).device
    dtype = model.diffusion_head.weight.dtype
    rebuilt = rebuilt.to(device=device, dtype=dtype).eval()
    positions = torch.arange(64, device=device, dtype=torch.long).unsqueeze(0)
    cosine, sine = rebuilt(positions, dtype)
    if not bool(torch.isfinite(cosine).all().item()):
        raise RuntimeError("Rebuilt RoPE cosine probe is non-finite")
    if not bool(torch.isfinite(sine).all().item()):
        raise RuntimeError("Rebuilt RoPE sine probe is non-finite")
    model.encoder.rotary_emb = rebuilt
    return {
        "policy": "always_rebuild_nonpersistent_buffer_after_checkpoint_load",
        "shape": list(rebuilt.inv_freq.shape),
        "dtype": str(rebuilt.inv_freq.dtype),
        "device": str(rebuilt.inv_freq.device),
        "finite": True,
    }
