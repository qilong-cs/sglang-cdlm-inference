"""Append-only evaluation artifact store with run locking and atomic no-clobber commits."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from .common import canonical_bytes, canonical_hash, safe_id, sha256_file


class ArtifactStore:
    def __init__(self, root: Path):
        self.root = root.resolve()
        self.manifests = self.root / "manifests"
        self.runs = self.root / "runs"

    def manifest_dir(self, manifest_id: str) -> Path:
        return self.manifests / safe_id(manifest_id, "manifest ID")

    def run_dir(self, run_id: str) -> Path:
        return self.runs / safe_id(run_id, "run ID")

    @staticmethod
    def write_once(path: Path, value: Any) -> str:
        payload = (
            json.dumps(
                value,
                indent=2,
                sort_keys=True,
                ensure_ascii=False,
                allow_nan=False,
            ).encode()
            + b"\n"
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        except FileExistsError:
            existing = path.read_bytes()
            if existing != payload:
                raise RuntimeError(f"Refusing to overwrite immutable artifact: {path}")
            return sha256_file(path)
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        directory = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
        return sha256_file(path)

    @staticmethod
    def write_bytes_once(path: Path, payload: bytes) -> str:
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        except FileExistsError:
            if path.read_bytes() != payload:
                raise RuntimeError(f"Refusing to overwrite immutable artifact: {path}")
            return sha256_file(path)
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        return sha256_file(path)

    @staticmethod
    def write_jsonl_once(path: Path, rows: list[dict[str, Any]]) -> str:
        payload = b"".join(canonical_bytes(row) + b"\n" for row in rows)
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        except FileExistsError:
            if path.read_bytes() != payload:
                raise RuntimeError(f"Refusing to overwrite immutable artifact: {path}")
            return sha256_file(path)
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        return sha256_file(path)

    def acquire_lock(self, run_id: str) -> Path:
        directory = self.run_dir(run_id)
        directory.mkdir(parents=True, exist_ok=True)
        lock = directory / ".writer.lock"
        payload = {
            "pid": os.getpid(),
            "process_start_hint": Path(f"/proc/{os.getpid()}").stat().st_ctime_ns,
        }
        encoded = (
            json.dumps(
                payload,
                indent=2,
                sort_keys=True,
                ensure_ascii=False,
                allow_nan=False,
            ).encode()
            + b"\n"
        )
        try:
            descriptor = os.open(
                lock,
                os.O_WRONLY | os.O_CREAT | os.O_EXCL,
                0o600,
            )
        except FileExistsError as exc:
            raise RuntimeError(
                f"Run already has a writer lock: {lock}; "
                "explicit owner recovery is required"
            ) from exc
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(encoded)
            handle.flush()
            os.fsync(handle.fileno())
        return lock

    @staticmethod
    def release_lock(lock: Path) -> None:
        if not lock.exists():
            return
        value = json.loads(lock.read_text())
        if value.get("pid") != os.getpid():
            raise RuntimeError("Refusing to release another process's run lock")
        lock.unlink()

    def commit_generation(
        self, run_id: str, logical_key: str, value: dict[str, Any]
    ) -> str:
        safe_id(logical_key, "logical key")
        body = dict(value)
        digest = canonical_hash(body, kind="sigma-generation-record-v1")
        return self.write_once(
            self.run_dir(run_id) / "generations" / f"{logical_key}.json",
            {**body, "generation_record_sha256": digest},
        )

    def commit_attempt(
        self, run_id: str, attempt_id: str, value: dict[str, Any]
    ) -> str:
        return self.write_once(
            self.run_dir(run_id)
            / "attempts"
            / f"{safe_id(attempt_id, 'attempt ID')}.json",
            value,
        )

    def commit_score(
        self, run_id: str, revision: str, logical_key: str, value: dict[str, Any]
    ) -> str:
        return self.write_once(
            self.run_dir(run_id)
            / "scores"
            / safe_id(revision, "score revision")
            / f"{safe_id(logical_key, 'logical key')}.json",
            value,
        )

    @staticmethod
    def read_json(path: Path) -> dict[str, Any]:
        value = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(value, dict):
            raise ValueError(f"Expected JSON object: {path}")
        return value
