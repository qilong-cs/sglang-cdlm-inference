"""Benchmark-only nonstreaming ingress for the Sigma AIPerf matrix."""

import argparse
import asyncio
import json
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

from benchmark_helpers import request_json
from fastapi import FastAPI, HTTPException, Request
from hf_reference import SAMPLER, HuggingFace


class Cohorts:
    def __init__(self, capacity, backend, delay=0.005):
        self.capacity, self.backend, self.delay = capacity, backend, delay
        self.queue = asyncio.Queue(128)

    async def submit(self, payload):
        future = asyncio.get_running_loop().create_future()
        self.queue.put_nowait((time.monotonic(), payload, future))
        return await future

    async def run(self):
        while True:
            batch = [await self.queue.get()]
            deadline = batch[0][0] + self.delay
            while len(batch) < self.capacity:
                try:
                    row = (
                        self.queue.get_nowait()
                        if not self.queue.empty()
                        else await asyncio.wait_for(
                            self.queue.get(), max(0, deadline - time.monotonic())
                        )
                    )
                except TimeoutError:
                    break
                batch.append(row)
            try:
                ids = [row[1]["rid"] for row in batch]
                dispatched = time.monotonic()
                values = await self.backend([row[1] for row in batch])
                if len(values) != len(ids):
                    raise ValueError("Incorrect cohort response count")
                by_id = {result["meta_info"]["id"]: result for result in values}
                if set(by_id) != set(ids):
                    raise ValueError("Incorrect cohort response identities")
                for _, payload, future in batch:
                    if not future.done():
                        future.set_result((by_id[payload["rid"]], ids, dispatched))
            except Exception as exc:
                for _, _, future in batch:
                    if not future.done():
                        future.set_exception(exc)


def hf_generate(hf, rows, witness, *, on_commit=None, steps=8, sampler="ddim"):
    torch, model = hf.torch, hf.model
    first = rows[0]["sampling_params"]
    cap = first["max_new_tokens"]
    natural = not first["ignore_eos"]
    if any(
        row["sampling_params"]["max_new_tokens"] != cap
        or row["sampling_params"]["ignore_eos"] != first["ignore_eos"]
        or row["sampling_params"].get("stop_token_ids") != first.get("stop_token_ids")
        for row in rows
    ):
        raise ValueError("Incompatible HF cohort generation settings")
    lengths = [len(row["input_ids"]) for row in rows]
    if not natural and len(set(lengths)) != 1:
        raise ValueError("Fixed workload requires equal prompt lengths")
    width = max(lengths)
    ids = torch.tensor(
        [
            [0] * (width - length) + row["input_ids"]
            for row, length in zip(rows, lengths, strict=True)
        ],
        device="cuda",
    )
    mask = (
        torch.arange(width, device="cuda")[None, :]
        >= torch.tensor([width - length for length in lengths], device="cuda")[:, None]
    )
    eos = set(first.get("stop_token_ids", [])) if natural else set()
    finished = [False] * len(rows)
    blocks, block_events = [], []
    encode = model._encode_clean

    class AllFinished(Exception):
        pass

    def commit(tokens, start, *args, **kwargs):
        if start and natural:
            event = torch.cuda.Event(enable_timing=True)
            event.record()
            block_events.append(event)
            # W8's existing EOS detection materializes each output block.
            block = tokens.tolist()
            if on_commit is not None:
                on_commit(len(blocks) + 1)
            blocks.append(block)
            for index, row in enumerate(block):
                finished[index] |= any(token in eos for token in row)
            if all(finished):
                raise AllFinished
        return encode(tokens, start, *args, **kwargs)

    generators = [
        torch.Generator(device="cuda").manual_seed(
            r["sampling_params"]["sampling_seed"]
        )
        for r in rows
    ]
    randn = torch.randn
    shapes = []
    draws = 0
    draws_per_block = steps + 1 if sampler == "ddpm" else 1
    generation_start = None

    def noise(*shape, **kwargs):
        nonlocal draws, generation_start
        # The pinned HF DDPM transition passes z.shape as a single argument.
        dimensions = (
            tuple(shape[0])
            if len(shape) == 1 and isinstance(shape[0], (tuple, list))
            else shape
        )
        if dimensions == (len(rows), 32, model.config.embed_dim):
            if natural and draws == 0:
                generation_start = torch.cuda.Event(enable_timing=True)
                generation_start.record()
            draws += 1
            kwargs.pop("generator", None)
            return torch.cat(
                [randn(1, *dimensions[1:], generator=g, **kwargs) for g in generators]
            )
        return randn(*shape, **kwargs)

    hook = model.encoder.register_forward_pre_hook(
        lambda _, args: shapes.append(args[0].shape[0])
    )
    try:
        with (
            patch.object(torch, "randn", noise),
            patch.object(model, "_encode_clean", commit),
        ):
            try:
                result, _ = model.generate(
                    input_ids=ids,
                    attention_mask=mask,
                    max_new_tokens=cap,
                    **dict(SAMPLER, steps=steps, sampler=sampler),
                )
                if natural:
                    event = torch.cuda.Event(enable_timing=True)
                    event.record()
                    block_events.append(event)
                tails = result[:, width:].tolist()
                if natural and on_commit is not None:
                    on_commit(draws // draws_per_block)
            except AllFinished:
                tails = [
                    sum((block[i] for block in blocks), []) for i in range(len(rows))
                ]
    finally:
        hook.remove()
    block_count, extra_draws = divmod(draws, draws_per_block)
    if (
        extra_draws
        or not shapes
        or set(shapes) != {len(rows)}
        or not 0 < block_count <= cap // 32
        or any(len(tokens) != block_count * 32 for tokens in tails)
        or (not natural and block_count != cap // 32)
    ):
        raise ValueError(
            "HF length, physical batch or request-local RNG contract failed"
        )
    block_seconds = (
        [generation_start.elapsed_time(event) / 1000 for event in block_events]
        if generation_start is not None
        else []
    )
    witness.write(
        json.dumps(
            {
                "ids": [r["rid"] for r in rows],
                "forward_batch_sizes": shapes,
                "noise_draws_per_row": draws,
                "steps": steps,
                "sampler": sampler,
                "output_blocks_per_row": block_count,
                "block_completion_device_seconds": block_seconds,
            }
        )
        + "\n"
    )
    witness.flush()
    output = []
    for row, length, tokens in zip(rows, lengths, tails, strict=True):
        end = next((i + 1 for i, token in enumerate(tokens) if token in eos), None)
        tokens = tokens[:end]
        output.append(
            {
                "text": hf.tokenizer.decode(tokens, skip_special_tokens=True),
                "output_ids": tokens,
                "meta_info": {
                    "id": row["rid"],
                    "prompt_tokens": length,
                    "completion_tokens": len(tokens),
                    "finish_reason": {"type": "stop" if end is not None else "length"},
                    "seed": row["sampling_params"]["sampling_seed"],
                },
            }
        )
    return output


def main():
    import uvicorn

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["HF1", "HF8", "I1", "I8", "C8"])
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--upstream-port", type=int, required=True)
    parser.add_argument("--timeout", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mock", action="store_true")
    parser.add_argument("--coalescing-ms", type=int, required=True)
    args = parser.parse_args()
    hf = (
        HuggingFace(args.model)
        if args.mode.startswith("HF") and not args.mock
        else None
    )
    requests = (args.output / "requests.jsonl").open("x", buffering=1)
    witness = (args.output / "hf-execution.jsonl").open("x", buffering=1)
    executor = ThreadPoolExecutor(max_workers=1 if hf else 128)
    app = FastAPI()

    async def batch(rows):
        if args.mock:
            await asyncio.sleep(0.01)
            values = []
            for row in rows:
                params = row["sampling_params"]
                cap = params["max_new_tokens"]
                length = (
                    cap
                    if params["ignore_eos"] or len(row["input_ids"]) % 3 == 0
                    else 1 + len(row["input_ids"]) % (cap - 1)
                )
                values.append(
                    {
                        "text": "ok",
                        "output_ids": [1] * length,
                        "meta_info": {
                            "id": row["rid"],
                            "seed": params["sampling_seed"],
                            "finish_reason": {
                                "type": "length" if length == cap else "stop"
                            },
                        },
                    }
                )
            return values
        loop = asyncio.get_running_loop()
        if hf:
            return await loop.run_in_executor(executor, hf_generate, hf, rows, witness)
        payload = rows[0]
        native_ids = None
        if args.mode == "I8":
            prefix = f"static-{uuid.uuid4().hex}-{len(rows)}"
            native_ids = [f"{prefix}-{index}" for index in range(len(rows))]
            payload = {
                "rid": native_ids,
                **{
                    key: [row[key] for row in rows]
                    for key in ("input_ids", "sampling_params")
                },
            }
        response = await loop.run_in_executor(
            executor,
            request_json,
            f"http://127.0.0.1:{args.upstream_port}/generate",
            payload,
            args.timeout,
        )
        values = response if isinstance(response, list) else [response]
        if native_ids is not None:
            external = dict(zip(native_ids, (row["rid"] for row in rows), strict=True))
            for result in values:
                meta = result["meta_info"]
                native_id = meta["id"]
                meta["id"] = external[native_id]
                meta["benchmark_upstream_id"] = native_id
        return values

    collector = Cohorts(
        1 if args.mode == "HF1" else 8, batch, delay=args.coalescing_ms / 1000
    )
    seen = set()

    @app.on_event("startup")
    async def startup():
        app.state.worker = asyncio.create_task(collector.run())

    @app.on_event("shutdown")
    async def shutdown():
        app.state.worker.cancel()
        await asyncio.gather(app.state.worker, return_exceptions=True)
        executor.shutdown(cancel_futures=True)
        witness.close()
        requests.close()

    @app.get("/health")
    async def health():
        return {"ready": True}

    @app.post("/generate")
    async def generate(request: Request):
        arrived = time.monotonic()
        payload = await request.json()
        rid = payload.get("rid")
        try:
            if (
                not isinstance(rid, str)
                or rid in seen
                or payload.get("stream") is not False
            ):
                raise ValueError("Duplicate or malformed request")
            seen.add(rid)
            if args.mode in {"HF1", "HF8", "I8"}:
                result, members, dispatched = await asyncio.wait_for(
                    collector.submit(payload), args.timeout
                )
            else:
                dispatched = time.monotonic()
                (result,) = await asyncio.wait_for(batch([payload]), args.timeout)
                members = None
            meta = result["meta_info"]
            ids = result.get("output_ids", meta.get("output_token_ids"))
            params = payload["sampling_params"]
            cap = params["max_new_tokens"]
            reason = meta["finish_reason"]["type"]
            if (
                meta["id"] != rid
                or meta.get("seed") != payload["sampling_params"]["sampling_seed"]
                or not isinstance(ids, list)
                or (meta.get("output_token_ids", ids) != ids)
                or not 0 <= len(ids) <= cap
                or reason
                not in ({"length"} if params["ignore_eos"] else {"length", "stop"})
                or (reason == "length" and len(ids) != cap)
            ):
                raise ValueError("Bad response identity or fixed-length accounting")
            requests.write(
                json.dumps(
                    {
                        "rid": rid,
                        "client_id": request.headers.get("x-request-id"),
                        "payload": payload,
                        "response": result,
                        "members": members,
                        "arrival": arrived,
                        "dispatch": dispatched,
                        "completion": time.monotonic(),
                    }
                )
                + "\n"
            )
            return result
        except Exception as exc:
            requests.write(json.dumps({"rid": rid, "error": str(exc)}) + "\n")
            raise HTTPException(
                504 if isinstance(exc, TimeoutError) else 502,
                str(exc) or type(exc).__name__,
            ) from exc

    uvicorn.run(app, host="127.0.0.1", port=args.port, timeout_graceful_shutdown=10)


if __name__ == "__main__":
    main()
