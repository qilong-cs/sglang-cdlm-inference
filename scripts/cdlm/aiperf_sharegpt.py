"""Prepare private, immutable single-turn ShareGPT workloads."""

import hashlib
import json
import random
import statistics
from collections import Counter

from benchmark_helpers import percentile

REPOSITORY = "anon8231489123/ShareGPT_Vicuna_unfiltered"
FILENAME = "ShareGPT_V3_unfiltered_cleaned_split.json"
PROTOCOL = "sharegpt-natural-eos-v1"


def distribution(values):
    return {
        "min": min(values),
        "mean": statistics.mean(values),
        "max": max(values),
        **{f"p{p}": percentile(values, p / 100) for p in (50, 90, 95, 99)},
    }


def prepare(args, tokenizer, eos):
    source = args.dataset_file
    if source is None or not source.is_file():
        raise ValueError(f"Provide --dataset-file pointing to local {FILENAME}")
    if args.osl < 32 or args.osl % 32 or args.osl + 34 > 2048:
        raise ValueError("ShareGPT cap must be block aligned and fit context 2048")
    raw = source.read_bytes()
    records = json.loads(raw)
    if not isinstance(records, list):
        raise ValueError("Expected a ShareGPT V3 JSON array")
    rejected, ids_seen, prompts_seen, eligible = Counter(), set(), set(), []
    for row in records:
        if (
            not isinstance(row, dict)
            or not isinstance(row.get("id"), str)
            or not row["id"].strip()
        ):
            rejected["invalid_id"] += 1
            continue
        source_id = row["id"]
        if source_id in ids_seen:
            rejected["duplicate_id"] += 1
            continue
        ids_seen.add(source_id)
        turns = row.get("conversations")
        if (
            not isinstance(turns, list)
            or len(turns) < 2
            or not all(isinstance(turn, dict) for turn in turns[:2])
            or [turn.get("from") for turn in turns[:2]] != ["human", "gpt"]
        ):
            rejected["malformed_or_unsupported_roles"] += 1
            continue
        prompt, answer = (turn.get("value") for turn in turns[:2])
        if not all(
            isinstance(value, str) and value.strip() for value in (prompt, answer)
        ):
            rejected["empty_or_unsupported_content"] += 1
            continue
        tokens = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=True,
            add_generation_prompt=True,
            return_dict=False,
        )
        if not all(
            type(token) is int and 0 <= token < len(tokenizer) for token in tokens
        ):
            rejected["invalid_token_ids"] += 1
            continue
        if len(tokens) < 4:
            rejected["short_prompt"] += 1
            continue
        if len(tokens) > 1024:
            rejected["overlength_prompt"] += 1
            continue
        aligned = (len(tokens) + 31) // 32 * 32
        if aligned + args.osl + 2 > 2048:
            rejected["context_overflow"] += 1
            continue
        key = tuple(tokens)
        if key in prompts_seen:
            rejected["duplicate_prompt"] += 1
            continue
        prompts_seen.add(key)
        eligible.append(
            (source_id, tokens, len(tokenizer.encode(answer, add_special_tokens=False)))
        )
    count = args.subset or 512
    if len(eligible) < count + 192:
        raise ValueError(
            f"Need {count + 192} eligible conversations; got {len(eligible)}"
        )
    if not eos or any(
        type(token) is not int or not 0 <= token < len(tokenizer) for token in eos
    ):
        raise ValueError("Invalid pinned EOS IDs")

    def stats(rows):
        return {
            "input_tokens": distribution([len(row[1]) for row in rows]),
            "historical_response_tokens": distribution([row[2] for row in rows]),
        }

    provenance = {
        "repository": REPOSITORY,
        "canonical_filename": FILENAME,
        "source_revision": args.dataset_revision,
        "source_size_bytes": len(raw),
        "source_sha256": hashlib.sha256(raw).hexdigest(),
        "schema": "ShareGPT V3 JSON array",
        "tokenizer_files_sha256": {
            name: hashlib.sha256((args.model / name).read_bytes()).hexdigest()
            for name in (
                "tokenizer.json",
                "tokenizer_config.json",
                "chat_template.jinja",
            )
            if (args.model / name).is_file()
        },
        "raw_conversations": len(records),
        "eligible": len(eligible),
        "exclusions": dict(rejected),
        "eligible_lengths": stats(eligible),
        "protocol": PROTOCOL,
        "context": 2048,
        "cap": args.osl,
        "stop_token_ids": sorted(eos),
    }

    # Reserve common screen/warmup pools before deriving repeat-specific orders.
    order = random.Random(17).sample(eligible, len(eligible))
    output = {}
    for seed in args.repeats:
        rng = random.Random(seed)
        measured = rng.sample(order[192:], count)
        groups = {"warmup": order[:64], "screen": order[64:192], "data": measured}
        seeds = iter(rng.sample(range(1, 2**31), count + 192))
        payloads, logical = {}, {}
        for name, rows in groups.items():
            payloads[name], logical[name] = [], []
            for source_id, tokens, reference_length in rows:
                payloads[name].append(
                    dict(
                        input_ids=tokens,
                        stream=False,
                        sampling_params=dict(
                            temperature=0,
                            ignore_eos=False,
                            sampling_seed=next(seeds),
                            max_new_tokens=args.osl,
                            stop_token_ids=sorted(eos),
                        ),
                    )
                )
                logical[name].append(
                    dict(
                        logical_id=f"sharegpt/{seed}/{source_id}",
                        source_id=source_id,
                        reference_length=reference_length,
                    )
                )
        output[seed] = dict(
            dataset="sharegpt",
            population=len(eligible),
            **payloads,
            logical=logical,
            provenance=provenance,
            sampled_lengths=stats(measured),
        )
    return output
