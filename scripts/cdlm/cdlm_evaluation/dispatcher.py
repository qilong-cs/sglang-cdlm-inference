"""Bounded fair dispatcher for independent TP=1 generation replicas."""

from __future__ import annotations

import concurrent.futures
import time
from dataclasses import dataclass
from typing import Callable, Iterable

from .backends import GenerationBackend
from .common import AttemptRecord, GenerationRequest, GenerationResult


@dataclass(frozen=True)
class DispatchOutcome:
    results: tuple[GenerationResult, ...]
    attempts: tuple[AttemptRecord, ...]
    makespan_seconds: float


def dispatch(
    requests: Iterable[GenerationRequest],
    backends: list[GenerationBackend],
    *,
    per_replica_concurrency: int,
    on_result: Callable[[GenerationResult], None] | None = None,
    max_attempts: int = 1,
    generate=None,
    stop_requested: Callable[[], bool] | None = None,
) -> DispatchOutcome:
    if not backends or per_replica_concurrency < 1 or max_attempts != 1:
        raise ValueError(
            "Phase 5 dispatcher requires backends, positive capacity, and no ambiguous automatic retry"
        )
    for backend in backends:
        if per_replica_concurrency > backend.capabilities().max_in_flight:
            raise ValueError(
                f"Requested concurrency exceeds {backend.replica_id} capability"
            )
    generate = generate or (lambda backend, request: backend.generate(request))
    stop_requested = stop_requested or (lambda: False)
    pending = list(requests)
    if len({request.request_id for request in pending}) != len(pending):
        raise ValueError("Duplicate logical request IDs")
    indexed = {request.request_id: index for index, request in enumerate(pending)}
    results: dict[str, GenerationResult] = {}
    attempts: list[AttemptRecord] = []
    started = time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(
        max_workers=len(backends) * per_replica_concurrency
    ) as pool:
        active: dict[
            concurrent.futures.Future[GenerationResult],
            tuple[GenerationRequest, GenerationBackend, float],
        ] = {}
        cursor = 0
        slots = {backend.replica_id: per_replica_concurrency for backend in backends}
        while cursor < len(pending) or active:
            if stop_requested():
                raise RuntimeError("dispatch cancelled by result consumer")
            made_progress = True
            while cursor < len(pending) and made_progress:
                made_progress = False
                for backend in backends:
                    if cursor >= len(pending) or stop_requested():
                        break
                    if slots[backend.replica_id] > 0:
                        request = pending[cursor]
                        cursor += 1
                        slots[backend.replica_id] -= 1
                        submitted = time.monotonic()
                        active[pool.submit(generate, backend, request)] = (
                            request,
                            backend,
                            submitted,
                        )
                        made_progress = True
            if not active:
                raise RuntimeError(
                    "Dispatcher deadlock: no active work and no capacity"
                )
            done, _ = concurrent.futures.wait(
                active, return_when=concurrent.futures.FIRST_COMPLETED
            )
            for future in done:
                request, backend, submitted = active.pop(future)
                slots[backend.replica_id] += 1
                latency = time.monotonic() - submitted
                try:
                    result = future.result()
                    if request.request_id in results:
                        raise RuntimeError("Duplicate valid logical completion")
                    results[request.request_id] = result
                    attempts.append(
                        AttemptRecord(
                            request.request_id,
                            f"{request.request_id}.attempt-0",
                            backend.replica_id,
                            "generated",
                            latency,
                        )
                    )
                    if on_result is not None:
                        on_result(result)
                except Exception as exc:
                    attempts.append(
                        AttemptRecord(
                            request.request_id,
                            f"{request.request_id}.attempt-0",
                            backend.replica_id,
                            "failed_infrastructure",
                            latency,
                            type(exc).__name__,
                            str(exc)[:2048],
                            isinstance(exc, TimeoutError),
                        )
                    )
                    raise
    ordered = tuple(
        results[request_id]
        for request_id, _ in sorted(indexed.items(), key=lambda item: item[1])
    )
    return DispatchOutcome(ordered, tuple(attempts), time.monotonic() - started)
