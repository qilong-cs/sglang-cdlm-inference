"""CPU checks for benchmark scheduling and client record reconciliation."""

import asyncio
import sys
import unittest
from pathlib import Path

from sglang.test.ci.ci_register import register_cpu_ci

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts/cdlm"))
from aiperf_benchmark_endpoint import Cohorts
from benchmark_aiperf import CONCURRENCY, MODES, REPEATS, normalize, replay

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


class CohortTests(unittest.IsolatedAsyncioTestCase):
    async def test_serial_and_static_fifo_all_concurrencies(self):
        for cap in (1, 8):
            for concurrency in CONCURRENCY:
                calls = []

                async def backend(rows):
                    calls.append([row["rid"] for row in rows])
                    await asyncio.sleep(0.001)
                    return [{"meta_info": {"id": row["rid"]}} for row in reversed(rows)]

                queue = Cohorts(cap, backend)
                worker = asyncio.create_task(queue.run())
                try:
                    results = await asyncio.wait_for(
                        asyncio.gather(
                            *(queue.submit({"rid": str(i)}) for i in range(concurrency))
                        ),
                        3,
                    )
                finally:
                    worker.cancel()
                    await asyncio.gather(worker, return_exceptions=True)
                self.assertEqual(
                    [r["meta_info"]["id"] for r, _, _ in results],
                    [str(i) for i in range(concurrency)],
                )
                self.assertEqual(
                    [rid for call in calls for rid in call],
                    [str(i) for i in range(concurrency)],
                )
                self.assertEqual(max(map(len, calls)), min(cap, concurrency))

    async def test_missing_row_fails_every_member(self):
        async def backend(rows):
            return []

        queue = Cohorts(8, backend)
        worker = asyncio.create_task(queue.run())
        try:
            with self.assertRaisesRegex(ValueError, "response count"):
                await asyncio.wait_for(queue.submit({"rid": "0"}), 1)
        finally:
            worker.cancel()
            await asyncio.gather(worker, return_exceptions=True)


class ReplayTests(unittest.TestCase):
    def test_matrix(self):
        self.assertEqual(len(MODES) * len(CONCURRENCY), 30)
        self.assertEqual(
            len(MODES) * len(REPEATS) * sum(max(64, 8 * c) for c in CONCURRENCY), 9600
        )

    def test_latency_and_identity(self):
        data = replay([{"input_ids": [1]}, {"input_ids": [2]}], "measured")
        ingress = [
            {
                "rid": p["rid"],
                "payload": p,
                "client_id": str(i),
                "response": {"meta_info": {}, "output_ids": [7, 8]},
            }
            for i, session in enumerate(data["data"])
            for p in session["payloads"]
        ]
        client = [
            {
                "metadata": {
                    "x_request_id": str(i),
                    "request_start_ns": i * 10,
                    "request_end_ns": i * 10 + 10,
                }
            }
            for i in (1, 0)
        ]
        summary = normalize(data, ingress, client, 1)
        self.assertEqual(summary["tokens"], 4)
        self.assertEqual(summary["peak_concurrency"], 1)
        client[0]["metadata"]["x_request_id"] = "unknown"
        with self.assertRaisesRegex(ValueError, "does not match"):
            normalize(data, ingress, client, 1)


class ShareGPTTests(unittest.TestCase):
    def test_filter_and_freeze(self):
        import json
        from tempfile import TemporaryDirectory
        from types import SimpleNamespace

        from aiperf_sharegpt import prepare

        class Tokenizer:
            def __len__(self):
                return 2048

            def apply_chat_template(self, messages, **kwargs):
                assert len(messages) == 1 and messages[0]["role"] == "user"
                assert kwargs["add_generation_prompt"] and kwargs["tokenize"]
                return [1, 2, 3, int(messages[0]["content"])]

            def encode(self, _text, **kwargs):
                assert not kwargs["add_special_tokens"]
                return [7, 8]

        def conversation(index, content, role="human"):
            return {
                "id": str(index),
                "conversations": [
                    {"from": role, "value": content},
                    {"from": "gpt", "value": "answer"},
                ],
            }

        with TemporaryDirectory() as folder:
            path = Path(folder) / "source.json"
            rows = [conversation(i, str(i)) for i in range(256)]
            rows.extend(
                [
                    conversation(0, "3"),
                    conversation(256, "5"),
                    conversation(257, "6", "system"),
                    conversation(258, ""),
                ]
            )
            path.write_text(json.dumps(rows))
            args = SimpleNamespace(
                dataset_file=path,
                osl=512,
                subset=64,
                repeats=[17, 18],
                dataset_revision=None,
                model=Path(folder),
            )
            values = prepare(args, Tokenizer(), {9})
            self.assertEqual(values, prepare(args, Tokenizer(), {9}))
            data = values[17]
            self.assertEqual(data["provenance"]["eligible"], 256)
            self.assertEqual(sum(data["provenance"]["exclusions"].values()), 4)
            self.assertEqual(
                sum(len(data[group]) for group in ("data", "screen", "warmup")), 256
            )
            self.assertEqual(
                len(
                    {
                        tuple(row["input_ids"])
                        for group in ("data", "screen", "warmup")
                        for row in data[group]
                    }
                ),
                256,
            )
            self.assertFalse(data["data"][0]["sampling_params"]["ignore_eos"])

    def test_variable_metrics(self):
        data = replay([{"input_ids": [1]}, {"input_ids": [2, 3]}], "measured")
        payloads = [session["payloads"][0] for session in data["data"]]
        ingress = [
            {
                "rid": p["rid"],
                "payload": p,
                "client_id": str(i),
                "response": {"meta_info": {}, "output_ids": [7] * (i + 1)},
            }
            for i, p in enumerate(payloads)
        ]
        client = [
            {
                "metadata": {
                    "x_request_id": str(i),
                    "request_start_ns": 0,
                    "request_end_ns": end,
                }
            }
            for i, end in enumerate((10**9, 4 * 10**9))
        ]
        metrics = normalize(data, ingress, client, 2)
        self.assertEqual(metrics["mean_individual_request_tps"], 0.75)
        self.assertEqual(metrics["latency_weighted_request_tps"], 0.6)
        self.assertEqual(metrics["output_tokens_per_second"], 0.75)


if __name__ == "__main__":
    unittest.main()
