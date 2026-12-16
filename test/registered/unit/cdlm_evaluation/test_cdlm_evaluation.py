"""CPU tests for CDLM evaluation and shared services."""

from __future__ import annotations

import sys
import tempfile
import unittest
from dataclasses import dataclass
from pathlib import Path
from unittest import mock

from sglang.test.ci.ci_register import register_cpu_ci

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "scripts/cdlm"))
from cdlm_evaluation.backends import SGLangBackend, _http_health
from cdlm_evaluation.common import (
    GenerationRequest,
    GenerationResult,
    ModelIdentity,
    PolicyIdentity,
    ScientificProfile,
    canonical_hash,
    derive_seed,
)
from cdlm_evaluation.data import BENCHMARKS, logical_key
from cdlm_evaluation.dispatcher import dispatch
from cdlm_evaluation.metrics import (
    aggregate_scores,
    comparison_eligibility,
    paired_counts,
    performance,
)
from cdlm_evaluation.scoring import boxed_values, last_number, score_gsm8k
from cdlm_evaluation.store import ArtifactStore

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


class SchemaTests(unittest.TestCase):
    def setUp(self) -> None:
        self.profile = ScientificProfile(
            name="paper_aligned_ddim32",
            model_id="nvidia/Nemotron-Labs-Sigma-3B-instruct",
            model_revision="057a0843f4979c1f8ef0182b194dd1133e85b764",
            sampler="ddim",
            steps=32,
            block_length=32,
            time_schedule="log_snr",
            guidance_scale=3.0,
            score_temp=0.3,
            self_conditioning="enabled",
            final_readout="argmax",
            seed_base=42,
            max_total_context_tokens=8192,
            max_new_tokens={"gsm8k": 1024, "math500": 4096, "ifeval": 2560},
            generation_stop_policy="fixed_budget_no_eos_stop_v1",
            scoring_normalization_policy="decode_skip_special_tokens_strip_v1",
            source_status="paper_aligned_independent_replication",
            seed_derivation="common_pairing_v1",
        )

    def test_registry_counts_and_metrics(self) -> None:
        self.assertEqual(
            {name: spec.expected_count for name, spec in BENCHMARKS.items()},
            {"gsm8k": 1319, "math500": 500, "ifeval": 541},
        )
        self.assertEqual(sum(spec.expected_count for spec in BENCHMARKS.values()), 2360)
        self.assertEqual(
            BENCHMARKS["ifeval"].primary_metric, "instruction_level_loose_accuracy"
        )

    def test_canonical_hash_rejects_nonfinite(self) -> None:
        with self.assertRaises(ValueError):
            canonical_hash({"bad": float("nan")})

    def test_seed_is_backend_and_order_independent(self) -> None:
        first = derive_seed(self.profile, "gsm8k", "gsm8k_test/000001")
        self.assertEqual(first, derive_seed(self.profile, "gsm8k", "gsm8k_test/000001"))
        self.assertNotEqual(
            first, derive_seed(self.profile, "gsm8k", "gsm8k_test/000002")
        )
        self.assertNotEqual(
            first,
            derive_seed(self.profile, "gsm8k", "gsm8k_test/000001", sample_index=1),
        )

    def test_historical_seed_exact_mapping_contract(self) -> None:
        historical = ScientificProfile(
            **{
                **self.profile.__dict__,
                "name": "historical_ddim32",
                "source_status": "recovered_historical_v5",
                "seed_derivation": "historical_v5_config_bound",
                "historical_config_sha256": "475bf20190d91f42de268c3e30f3c80c6524d19cdf35548563f4bcaee3a0e6b1",
            }
        )
        value = derive_seed(historical, "gsm8k", "gsm8k_test/000000")
        self.assertIsInstance(value, int)
        self.assertGreaterEqual(value, 0)
        self.assertLess(value, 1 << 63)

    def test_request_serialization_contains_no_gold(self) -> None:
        request = GenerationRequest(
            "request-1",
            "gsm8k",
            "item",
            "prompt",
            (1, 2),
            32,
            7,
            self.profile.name,
            self.profile.scientific_digest,
            None,
        )
        payload = request.to_generation_payload()
        self.assertNotIn("reference", payload)
        self.assertNotIn("answer", payload)
        self.assertNotIn("kwargs", payload)

    def test_logical_key_is_stable(self) -> None:
        self.assertEqual(
            logical_key("gsm8k", "x", 0, 0), logical_key("gsm8k", "x", 0, 0)
        )
        self.assertNotEqual(
            logical_key("gsm8k", "x", 0, 0), logical_key("gsm8k", "x", 0, 1)
        )


class ScoringTests(unittest.TestCase):
    def test_balanced_boxes(self) -> None:
        self.assertEqual(
            boxed_values(r"first \boxed{1}; final \boxed{\frac{14}{3}}"),
            ["1", r"\frac{14}{3}"],
        )
        self.assertEqual(boxed_values(r"broken \boxed{1"), [])

    def test_last_number_edges(self) -> None:
        raw, value = last_number(r"work then \boxed{-3/4}")
        self.assertEqual(raw, "-3/4")
        self.assertEqual((value.numerator, value.denominator), (-3, 4))
        self.assertEqual(last_number("1,234.5")[0], "1,234.5")

    def test_gsm8k_does_not_search_for_gold(self) -> None:
        verdict = score_gsm8k(
            {"answer": "reasoning #### 42"}, "42 appeared, but final answer is 7"
        )
        self.assertFalse(verdict["correct"])

    def test_gsm8k_malformed_is_incorrect_not_infrastructure(self) -> None:
        verdict = score_gsm8k({"answer": "#### 42"}, "no numeric answer")
        self.assertEqual(verdict["status"], "scored")
        self.assertFalse(verdict["correct"])


class BackendContractTests(unittest.TestCase):
    def test_empty_health_body_is_valid(self) -> None:
        response = mock.MagicMock()
        response.__enter__.return_value = response
        response.status = 200
        response.headers = {}
        response.read.return_value = b""
        with mock.patch("urllib.request.urlopen", return_value=response):
            self.assertEqual(
                _http_health("http://127.0.0.1:1/health", 1.0),
                {"status_code": 200, "content_type": None},
            )

    def test_exported_checkpoint_requires_exact_runtime_path(self) -> None:
        identity = ModelIdentity(
            "nvidia/Nemotron-Labs-Sigma-3B-instruct",
            "revision",
            None,
            "a" * 64,
            "b" * 64,
        )
        with tempfile.TemporaryDirectory() as directory:
            expected_path = Path(directory) / "export"
            expected_path.mkdir()
            backend = SGLangBackend(
                "http://127.0.0.1:1",
                "replica-0",
                "combined",
                "policy-v1",
                expected_path,
            )
            with (
                mock.patch(
                    "cdlm_evaluation.backends._http_health",
                    return_value={"status_code": 200},
                ),
                mock.patch(
                    "cdlm_evaluation.backends._http_json",
                    return_value={
                        "model_path": str(expected_path),
                        "weight_version": "policy-v1",
                    },
                ),
            ):
                self.assertEqual(
                    backend.verify_identity(identity)["identity_status"],
                    "fixed_serving_policy_verified",
                )

            wrong_path = Path(directory) / "wrong-export"
            wrong_path.mkdir()
            with (
                mock.patch(
                    "cdlm_evaluation.backends._http_health",
                    return_value={"status_code": 200},
                ),
                mock.patch(
                    "cdlm_evaluation.backends._http_json",
                    return_value={
                        "model_path": str(wrong_path),
                        "weight_version": "policy-v1",
                    },
                ),
            ):
                with self.assertRaisesRegex(RuntimeError, "model path mismatch"):
                    backend.verify_identity(identity)


@dataclass
class FakeCapabilities:
    max_in_flight: int = 8


class FakeBackend:
    def __init__(self, replica_id: str):
        self.replica_id = replica_id

    def capabilities(self):
        return FakeCapabilities()

    def generate(self, request: GenerationRequest) -> GenerationResult:
        return GenerationResult(
            request.request_id,
            request.benchmark,
            request.item_id,
            (request.seed % 100 + 1,),
            "x",
            "x",
            {"type": "length"},
            request.seed,
            request.seed,
            self.replica_id,
            "fake",
            "fake",
            PolicyIdentity(
                None,
                None,
                self.replica_id,
                self.replica_id,
                "fixed_checkpoint_verified",
            ),
            0.01,
            len(request.input_ids),
            0,
            {},
        )


class DispatcherTests(unittest.TestCase):
    def requests(self, count: int) -> list[GenerationRequest]:
        digest = "a" * 64
        return [
            GenerationRequest(
                f"r-{i}",
                "gsm8k",
                f"i-{i}",
                f"p-{i}",
                (1, 2),
                8,
                i,
                "test",
                digest,
                None,
            )
            for i in range(count)
        ]

    def test_multi_endpoint_stable_output_order(self) -> None:
        outcome = dispatch(
            self.requests(9),
            [FakeBackend("a"), FakeBackend("b")],
            per_replica_concurrency=2,
        )
        self.assertEqual(
            [row.request_id for row in outcome.results], [f"r-{i}" for i in range(9)]
        )
        self.assertEqual(len(outcome.attempts), 9)

    def test_duplicate_request_rejected(self) -> None:
        rows = self.requests(2)
        rows[1] = rows[0]
        with self.assertRaises(ValueError):
            dispatch(rows, [FakeBackend("a")], per_replica_concurrency=1)

    def test_capacity_rejected(self) -> None:
        with self.assertRaises(ValueError):
            dispatch(self.requests(1), [FakeBackend("a")], per_replica_concurrency=9)


class StoreAndMetricsTests(unittest.TestCase):
    def test_write_once_no_overwrite(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "value.json"
            ArtifactStore.write_once(path, {"a": 1})
            ArtifactStore.write_once(path, {"a": 1})
            with self.assertRaises(RuntimeError):
                ArtifactStore.write_once(path, {"a": 2})

    def test_run_lock_is_exclusive(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            store = ArtifactStore(Path(directory))
            lock = store.acquire_lock("run-1")
            with self.assertRaises(RuntimeError):
                store.acquire_lock("run-1")
            store.release_lock(lock)

    def test_ifeval_uses_micro_denominator(self) -> None:
        rows = [
            {
                "benchmark": "ifeval",
                "status": "scored",
                "details": {
                    "instruction_level_strict_correct": 1,
                    "instruction_level_loose_correct": 1,
                    "instruction_level_loose_total": 2,
                    "prompt_level_strict": False,
                    "prompt_level_loose": False,
                },
            },
            {
                "benchmark": "ifeval",
                "status": "scored",
                "details": {
                    "instruction_level_strict_correct": 1,
                    "instruction_level_loose_correct": 1,
                    "instruction_level_loose_total": 1,
                    "prompt_level_strict": True,
                    "prompt_level_loose": True,
                },
            },
        ]
        result = aggregate_scores(rows, {"ifeval": 2})["ifeval"]["metrics"]
        self.assertEqual(result["instruction_loose"]["accuracy"], 2 / 3)
        self.assertEqual(result["prompt_loose"]["accuracy"], 1 / 2)

    def test_performance_uses_cluster_window(self) -> None:
        result = performance(
            [{"output_ids": [1, 2], "latency_seconds": 1.0, "cached_tokens": 0}], 2.0, 2
        )
        self.assertEqual(result["cluster_output_tokens_per_second"], 1.0)
        self.assertEqual(result["output_tokens_per_gpu_equivalent_second"], 0.5)

    def test_comparison_eligibility(self) -> None:
        base = {
            "manifest_sha256": "a",
            "scientific_digest": "b",
            "score_revision": "c",
            "model_identity": {"x": 1},
            "backend": "hf",
        }
        candidate = {**base, "backend": "sglang"}
        self.assertEqual(
            comparison_eligibility(base, candidate)[0], "same_weight_backend_comparison"
        )

    def test_paired_counts_are_id_joined(self) -> None:
        left = [
            {"benchmark": "gsm8k", "item_id": "1", "status": "scored", "correct": True}
        ]
        right = [
            {"benchmark": "gsm8k", "item_id": "1", "status": "scored", "correct": False}
        ]
        self.assertEqual(
            paired_counts(left, right)["reference_correct_candidate_incorrect"], 1
        )


if __name__ == "__main__":
    unittest.main()
