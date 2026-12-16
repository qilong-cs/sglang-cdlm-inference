"""Reusable, reference-side-only scorers for GSM8K, MATH-500, and IFEval."""

from __future__ import annotations

import hashlib
import importlib
import json
import os
import re
import sys
import types
import unicodedata
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from pathlib import Path
from typing import Any, Mapping

from .common import ScoreResult, canonical_hash

NUMBER = re.compile(
    r"(?<![\w.])[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:/\d+(?:\.\d+)?)?"
)
FULL_TEXT = re.compile(r"\s*\\text\{(.*)\}\s*", re.DOTALL)


def canonical_text(value: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", value).strip().split()).casefold()


def boxed_values(text: str) -> list[str]:
    values: list[str] = []
    marker = r"\boxed{"
    start = 0
    while True:
        found = text.find(marker, start)
        if found < 0:
            return values
        index = found + len(marker)
        depth = 1
        while index < len(text) and depth:
            if text[index] == "{" and (index == 0 or text[index - 1] != "\\"):
                depth += 1
            elif text[index] == "}" and (index == 0 or text[index - 1] != "\\"):
                depth -= 1
            index += 1
        if depth == 0:
            values.append(text[found + len(marker) : index - 1])
            start = index
        else:
            start = found + len(marker)


def last_number(text: str) -> tuple[str | None, Fraction | None]:
    boxes = boxed_values(text)
    matches = NUMBER.findall(boxes[-1] if boxes else text)
    if not matches:
        return None, None
    raw = matches[-1]
    try:
        normalized = raw.replace(",", "")
        if "/" in normalized:
            left, right = normalized.split("/", 1)
            return raw, Fraction(Decimal(left)) / Fraction(Decimal(right))
        return raw, Fraction(Decimal(normalized))
    except (InvalidOperation, ValueError, ZeroDivisionError):
        return raw, None


def score_gsm8k(reference: Mapping[str, Any], text: str) -> dict[str, Any]:
    predicted_raw, predicted = last_number(text)
    gold_raw, gold = last_number(str(reference["answer"]).rsplit("####", 1)[-1])
    if gold is None:
        return {
            "status": "infrastructure_error",
            "correct": None,
            "reason": "unparseable_gold",
        }
    return {
        "status": "scored",
        "correct": predicted is not None and predicted == gold,
        "reason": None if predicted is not None else "prediction_parse_failure",
        "prediction": predicted_raw,
        "gold": gold_raw,
    }


def _parse_math(value: str) -> list[Any]:
    from math_verify import LatexExtractionConfig, parse

    config = [
        LatexExtractionConfig(try_extract_without_anchor=True, boxed_match_priority=-1)
    ]
    return parse(
        f"${value.strip()}$",
        extraction_config=config,
        fallback_mode="no_fallback",
        extraction_mode="first_match",
        parsing_timeout=10,
        raise_on_error=True,
    )


def classify_math_gold(raw: str) -> dict[str, Any]:
    raw = re.sub(r"(?<=\d),\\!(?=\d)", "", raw.strip()).rstrip(".,;: ")
    text_match = FULL_TEXT.fullmatch(raw)
    if text_match:
        normalized = canonical_text(text_match.group(1))
        if re.fullmatch(r"\([A-Ea-e]\)", normalized):
            normalized = normalized[1:-1]
        if not normalized:
            return {
                "status": "blocked",
                "meaningfully_scoreable": False,
                "reason": "empty_text_gold",
            }
        return {
            "status": "passed",
            "meaningfully_scoreable": True,
            "gold_type": "narrow_normalized_text",
            "normalized": normalized,
        }
    try:
        parsed = _parse_math(raw)
    except Exception as exc:
        return {
            "status": "blocked",
            "meaningfully_scoreable": False,
            "reason": "gold_parse_exception",
            "exception_type": type(exc).__name__,
        }
    if not parsed or any(isinstance(value, str) for value in parsed):
        if raw:
            return {
                "status": "passed",
                "meaningfully_scoreable": True,
                "gold_type": "normalized_latex_literal",
                "normalized": canonical_text(raw),
            }
        return {
            "status": "blocked",
            "meaningfully_scoreable": False,
            "reason": "gold_not_structured",
        }
    return {
        "status": "passed",
        "meaningfully_scoreable": True,
        "gold_type": "structured_math",
        "representation_sha256": canonical_hash(
            [str(value) for value in parsed], kind="sigma-math-gold-v1"
        ),
    }


def score_math500(
    reference: Mapping[str, Any], text: str, audit: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    raw_gold = str(reference["answer"])
    if (
        audit is None
        or audit.get("status") != "passed"
        or not audit.get("meaningfully_scoreable")
    ):
        return {
            "status": "infrastructure_error",
            "correct": None,
            "reason": "missing_passed_gold_audit",
        }
    if audit.get("raw_gold_sha256") != hashlib.sha256(raw_gold.encode()).hexdigest():
        return {
            "status": "infrastructure_error",
            "correct": None,
            "reason": "gold_audit_hash_mismatch",
        }
    boxes = boxed_values(text)
    if not boxes:
        return {
            "status": "scored",
            "correct": False,
            "reason": "missing_final_boxed_answer",
            "boxed_candidate_count": 0,
        }
    final = boxes[-1]
    if audit.get("gold_type") == "narrow_normalized_text":
        match = FULL_TEXT.fullmatch(final.strip())
        prediction = canonical_text(match.group(1) if match else final)
        if re.fullmatch(r"\([A-Ea-e]\)", prediction):
            prediction = prediction[1:-1]
        normalized_gold = audit.get(
            "normalized",
            audit.get("normalized_for_parser"),
        )
        return {
            "status": "scored",
            "correct": prediction == normalized_gold,
            "reason": None
            if prediction is not None
            else "boxed_text_contract_mismatch",
            "prediction": prediction,
            "boxed_candidate_count": len(boxes),
        }
    if audit.get("gold_type") == "normalized_latex_literal":
        prediction = canonical_text(final.strip().rstrip(".,;: "))
        return {
            "status": "scored",
            "correct": prediction == audit.get("normalized"),
            "reason": None,
            "prediction": prediction,
            "boxed_candidate_count": len(boxes),
        }
    try:
        gold = _parse_math(raw_gold)
    except Exception as exc:
        return {
            "status": "infrastructure_error",
            "correct": None,
            "reason": "gold_parse_regression",
            "exception_type": type(exc).__name__,
        }
    try:
        prediction = _parse_math(final)
    except Exception as exc:
        return {
            "status": "scored",
            "correct": False,
            "reason": "prediction_parse_exception",
            "exception_type": type(exc).__name__,
        }
    if not prediction or any(isinstance(value, str) for value in prediction):
        return {
            "status": "scored",
            "correct": False,
            "reason": "prediction_parse_failure",
        }
    try:
        from math_verify import verify

        correct = bool(verify(gold, prediction))
    except Exception as exc:
        return {
            "status": "infrastructure_error",
            "correct": None,
            "reason": "equivalence_exception",
            "exception_type": type(exc).__name__,
        }
    return {
        "status": "scored",
        "correct": correct,
        "reason": None,
        "boxed_candidate_count": len(boxes),
        "final_boxed_raw": final,
    }


def configure_ifeval_nltk() -> Path:
    """Register and validate the frozen offline NLTK resources."""

    try:
        import nltk
    except ImportError as exc:
        raise RuntimeError("IFEval requires the pinned nltk dependency") from exc
    override = os.environ.get("SIGMA_IFEVAL_NLTK_DATA")
    if not override:
        raise RuntimeError(
            "Set SIGMA_IFEVAL_NLTK_DATA to the directory containing the IFEval "
            "punkt and punkt_tab resources. See scripts/cdlm/README.md."
        )
    data_root = Path(override).expanduser().resolve()
    if not data_root.is_dir():
        raise RuntimeError(f"IFEval NLTK data directory does not exist: {data_root}")
    data_root_text = str(data_root)
    if data_root_text not in nltk.data.path:
        nltk.data.path.insert(0, data_root_text)
    for resource in ("tokenizers/punkt", "tokenizers/punkt_tab"):
        try:
            nltk.data.find(resource, paths=[data_root_text])
        except LookupError as exc:
            raise RuntimeError(
                f"Pinned IFEval NLTK resource is missing: {resource}"
            ) from exc
    return data_root


def load_ifeval_checker(source: Path) -> Any:
    source = source.resolve()
    if not (source / "evaluation_lib.py").is_file():
        raise FileNotFoundError(f"Pinned IFEval evaluation_lib.py is missing: {source}")
    configure_ifeval_nltk()
    try:
        from langdetect import DetectorFactory
    except ImportError as exc:
        raise RuntimeError("IFEval requires the pinned langdetect dependency") from exc
    DetectorFactory.seed = 0
    # The pinned Google Research snapshot uses absolute imports such as
    # ``from instruction_following_eval import instructions_registry`` even
    # when it is consumed directly from a source directory. Register that
    # directory as the expected package instead of modifying the frozen
    # scorer or adding it permanently to sys.path.
    package_name = "instruction_following_eval"
    existing = sys.modules.get(package_name)
    existing_paths = (
        [str(Path(path).resolve()) for path in getattr(existing, "__path__", ())]
        if existing is not None
        else []
    )
    if existing is not None and existing_paths != [str(source)]:
        raise RuntimeError("IFEval checker package identity changed in-process")
    if existing is None:
        package = types.ModuleType(package_name)
        package.__path__ = [str(source)]
        package.__package__ = package_name
        sys.modules[package_name] = package
    return importlib.import_module(f"{package_name}.evaluation_lib")


def score_ifeval(
    reference: Mapping[str, Any], prompt: str, text: str, checker_source: Path
) -> dict[str, Any]:
    library = load_ifeval_checker(checker_source)
    ids = list(reference["instruction_id_list"])
    kwargs = list(reference["kwargs"])
    if not ids or len(ids) != len(kwargs):
        return {
            "status": "infrastructure_error",
            "correct": None,
            "reason": "invalid_instruction_inventory",
        }
    example = library.InputExample(
        key=int(reference.get("key", 0)),
        instruction_id_list=ids,
        prompt=prompt,
        kwargs=kwargs,
    )
    mapping = {prompt: text}
    try:
        strict = [
            bool(x)
            for x in library.test_instruction_following_strict(
                example, mapping
            ).follow_instruction_list
        ]
        loose = [
            bool(x)
            for x in library.test_instruction_following_loose(
                example, mapping
            ).follow_instruction_list
        ]
    except Exception as exc:
        return {
            "status": "infrastructure_error",
            "correct": None,
            "reason": "checker_exception",
            "exception_type": type(exc).__name__,
        }
    if len(strict) != len(ids) or len(loose) != len(ids):
        return {
            "status": "infrastructure_error",
            "correct": None,
            "reason": "checker_count_mismatch",
        }
    details = [
        {
            "instruction_index": index,
            "instruction_id": instruction_id,
            "kwargs_sha256": canonical_hash(
                kwargs[index], kind="sigma-ifeval-kwargs-v1"
            ),
            "strict": strict[index],
            "loose": loose[index],
        }
        for index, instruction_id in enumerate(ids)
    ]
    return {
        "status": "scored",
        "correct": None,
        "reason": None,
        "instruction_level_strict_correct": sum(strict),
        "instruction_level_strict_total": len(strict),
        "instruction_level_loose_correct": sum(loose),
        "instruction_level_loose_total": len(loose),
        "prompt_level_strict": all(strict),
        "prompt_level_loose": all(loose),
        "instructions": details,
    }


def score_generation(
    *,
    benchmark: str,
    item_id: str,
    generation_sha256: str,
    text: str,
    reference: Mapping[str, Any],
    scorer_revision: str,
    prompt: str | None = None,
    math_audit: Mapping[str, Any] | None = None,
    ifeval_source: Path | None = None,
) -> ScoreResult:
    if benchmark == "gsm8k":
        verdict = score_gsm8k(reference, text)
    elif benchmark == "math500":
        verdict = score_math500(reference, text, math_audit)
    elif benchmark == "ifeval":
        if prompt is None or ifeval_source is None:
            verdict = {
                "status": "infrastructure_error",
                "correct": None,
                "reason": "missing_ifeval_checker_or_prompt",
            }
        else:
            verdict = score_ifeval(
                {**reference, "key": int(item_id)},
                prompt,
                text,
                ifeval_source,
            )
    else:
        raise ValueError(f"Unsupported benchmark: {benchmark}")
    correct = verdict.get("correct")
    reward = float(correct) if isinstance(correct, bool) else None
    return ScoreResult(
        generation_sha256=generation_sha256,
        benchmark=benchmark,
        item_id=item_id,
        scorer_id="sigma_three_benchmark_v1",
        scorer_revision=scorer_revision,
        reference_sha256=canonical_hash(dict(reference), kind="sigma-reference-v1"),
        normalized_text_sha256=hashlib.sha256(text.encode()).hexdigest(),
        status=str(verdict["status"]),
        correct=correct,
        reward=reward,
        reason=verdict.get("reason"),
        details={
            k: v for k, v in verdict.items() if k not in {"status", "correct", "reason"}
        },
    )


def load_historical_math500_audit(
    data_root: Path,
    dataset_rows: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Load and independently validate the passed V5 MATH-500 gold audit."""

    audit_root = data_root / "reports/ddim32_v5/gates/math500_gold_audits"
    candidates: list[tuple[Path, Path, dict[str, Any]]] = []
    for summary_path in sorted(audit_root.glob("*/summary.json")):
        value = json.loads(summary_path.read_text(encoding="utf-8"))
        records_path = summary_path.parent / "math500_gold_audit.jsonl"
        if (
            isinstance(value, dict)
            and value.get("status") == "passed"
            and value.get("contract_version") == "math500_gold_v5_1"
            and value.get("expected_records") == 500
            and value.get("meaningfully_scoreable") == 500
            and value.get("unresolved_count") == 0
            and records_path.is_file()
        ):
            candidates.append((summary_path, records_path, value))
    if not candidates:
        raise FileNotFoundError(
            f"No passed historical MATH-500 gold audit under {audit_root}"
        )
    summary_path, records_path, summary = candidates[-1]
    records = []
    with records_path.open("r", encoding="utf-8") as handle:
        for number, line in enumerate(handle, 1):
            if line.strip():
                value = json.loads(line)
                if not isinstance(value, dict):
                    raise RuntimeError(f"Invalid historical MATH audit row {number}")
                records.append(value)
    if len(records) != 500:
        raise RuntimeError("Historical MATH gold audit does not contain 500 rows")
    by_id = {str(row.get("task_id", "")): row for row in records}
    if len(by_id) != 500:
        raise RuntimeError("Historical MATH gold audit task IDs are not unique")
    expected_ids = {str(row.get("unique_id", "")) for row in dataset_rows}
    if set(by_id) != expected_ids:
        raise RuntimeError("Historical MATH gold audit task coverage changed")
    for dataset_row in dataset_rows:
        task_id = str(dataset_row["unique_id"])
        audit = by_id[task_id]
        raw_gold = str(dataset_row["answer"])
        if (
            audit.get("raw_gold_sha256")
            != hashlib.sha256(raw_gold.encode("utf-8")).hexdigest()
        ):
            raise RuntimeError(f"Historical MATH gold hash mismatch for {task_id}")
        if audit.get("status") != "passed" or not audit.get("meaningfully_scoreable"):
            raise RuntimeError(f"Historical MATH gold is not scoreable for {task_id}")
    counts = {
        kind: sum(row.get("gold_type") == kind for row in records)
        for kind in ("structured_math", "narrow_normalized_text")
    }
    if counts != {"structured_math": 492, "narrow_normalized_text": 8}:
        raise RuntimeError(f"Historical MATH gold type counts changed: {counts}")
    receipt = {
        **summary,
        "source_summary_path": str(summary_path.resolve()),
        "source_summary_file_sha256": hashlib.sha256(
            summary_path.read_bytes()
        ).hexdigest(),
        "source_records_path": str(records_path.resolve()),
        "source_records_file_sha256": hashlib.sha256(
            records_path.read_bytes()
        ).hexdigest(),
        "source_status": "verified_from_artifact",
    }
    return records, receipt


def audit_math500(
    rows: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if len(rows) != 500:
        raise RuntimeError("MATH-500 gold audit requires exactly 500 rows")
    records = []
    for row in rows:
        task_id = str(row.get("unique_id", ""))
        raw = str(row.get("answer", ""))
        result = classify_math_gold(raw)
        records.append(
            {
                "task_id": task_id,
                "raw_gold_sha256": hashlib.sha256(raw.encode()).hexdigest(),
                **result,
            }
        )
    unique = len({row["task_id"] for row in records})
    passed = sum(bool(row.get("meaningfully_scoreable")) for row in records)
    summary = {
        "schema_version": 1,
        "contract_version": "math500_gold_v5_1",
        "status": "passed" if unique == 500 and passed == 500 else "blocked",
        "expected_records": 500,
        "meaningfully_scoreable": passed,
        "unresolved_count": 500 - passed,
        "gold_type_counts": {
            kind: sum(row.get("gold_type") == kind for row in records)
            for kind in ("structured_math", "narrow_normalized_text")
        },
        "records_sha256": canonical_hash(records, kind="sigma-math-audit-v1"),
    }
    return records, summary
