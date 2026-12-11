"""Repeat unchanged source reviews with both anonymous answer orders."""

import argparse
import json
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed

from judge_source_pairs import review_case
from summarize_source_pairs import core_outcome

from ragrag.artifacts import fingerprint, read_jsonl, write_json, write_jsonl
from ragrag.settings import ROOT, provider_settings


def ordered_case(case, mapping, order, repeat):
    labels = ("A", "B") if order == "original" else ("B", "A")
    return (
        {**case, "id": f"{case['id']}/order-{order}/r{repeat}",
         "answers": {label: case["answers"][old] for label, old in zip(("A", "B"), labels, strict=True)}},
        {label: mapping[old] for label, old in zip(("A", "B"), labels, strict=True)},
    )


def run(args):
    source, output = ROOT / args.review, ROOT / args.output
    output.mkdir(parents=True, exist_ok=False)
    cases = read_jsonl(source / "cases.jsonl")
    original = {row["id"]: row for row in read_jsonl(source / "results.jsonl")}
    mappings = json.loads((source / "mapping.json").read_text(encoding="utf-8"))
    comparisons = json.loads((source / "comparisons.json").read_text(encoding="utf-8"))
    prior = json.loads((source / "commitment.json").read_text(encoding="utf-8"))
    settings = provider_settings()
    if settings["LLM_MODEL"] != prior["model"]:
        raise ValueError("The order audit must retain the original model")
    groups = defaultdict(list)
    for case in cases:
        row = original[case["id"]]
        if row.get("error") or row.get("invalid_quotes"):
            continue
        if fingerprint(case) != row["input_hash"]:
            raise ValueError("The original reviewed request changed")
        groups[case["stock_code"]].append(case)
    selected = [
        case for code in sorted(groups)
        for case in sorted(groups[code], key=lambda item: fingerprint(["judge-order-v1", item["id"]]))[:args.per_company]
    ]
    jobs = [(case, order, repeat) for case in selected for order in ("original", "swapped")
            for repeat in range(args.repetitions)]
    jobs.sort(key=lambda job: fingerprint([job[0]["id"], job[1], job[2], "judge-order-requests-v1"]))
    write_jsonl(output / "selected-cases.jsonl", selected)
    write_json(output / "commitment.json", {
        "original_review": args.review, "original_cases_hash": fingerprint(cases),
        "selected_case_hash": fingerprint(selected), "cases": len(selected), "planned_calls": len(jobs),
        "companies": dict(Counter(case["stock_code"] for case in selected)),
        "comparison_counts": dict(Counter(case["id"].split("/", 1)[0] for case in selected)),
        "repetitions_per_order": args.repetitions, "model": settings["LLM_MODEL"],
        "prompt_hash": fingerprint(prior["prompt"]),
        "boundary": "Source-only judge robustness diagnostic on exposed development cases. Source text, "
                    "question, answer content, prompt and model stay fixed; only A/B labels change. "
                    "Previously valid reviews are sampled by company and deterministic hash, not by winner. "
                    "This tests repeat/order sensitivity, not factual accuracy or independence.",
    })

    def evaluate(job):
        case, order, repeat = job
        request, mapping = ordered_case(case, mappings[case["id"]], order, repeat)
        result = review_case(request, prior["prompt"], settings, usage_kind="source_pair_order_judge")
        result.update(original_id=case["id"], order=order, repeat=repeat, mapping=mapping,
                      original_input_hash=fingerprint(case))
        if not result.get("error") and not result.get("invalid_quotes"):
            pair = comparisons[case["id"].split("/", 1)[0]]
            result["mapped_winner"] = mapping.get(result["winner"], result["winner"])
            result["core_outcome"] = core_outcome(result, mapping, pair["first"], pair["second"])
        return result

    started, results = time.perf_counter(), []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        with (output / "results.jsonl").open("w", encoding="utf-8") as stream:
            for number, future in enumerate(as_completed([pool.submit(evaluate, job) for job in jobs]), 1):
                row = future.result()
                results.append(row)
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                stream.flush()
                if number % 20 == 0 or number == len(jobs):
                    print(json.dumps({"completed": number, "total": len(jobs)}), flush=True)
    by_key = {(row["original_id"], row["order"], row["repeat"]): row for row in results}
    order_pairs, repeat_pairs = [], []
    for case in selected:
        for repeat in range(args.repetitions):
            first = by_key[(case["id"], "original", repeat)]
            second = by_key[(case["id"], "swapped", repeat)]
            order_pairs.append((first, second))
        for order in ("original", "swapped"):
            for repeat in range(1, args.repetitions):
                repeat_pairs.append((by_key[(case["id"], order, 0)], by_key[(case["id"], order, repeat)]))

    def agreement(pairs):
        valid = [(a, b) for a, b in pairs if "mapped_winner" in a and "mapped_winner" in b]
        core = [(a, b) for a, b in valid if "score" in a["core_outcome"] and "score" in b["core_outcome"]]
        return {
            "planned_pairs": len(pairs), "valid_preference_pairs": len(valid), "valid_core_pairs": len(core),
            "mapped_preference_agrees": sum(a["mapped_winner"] == b["mapped_winner"] for a, b in valid),
            "core_delta_agrees": sum(a["core_outcome"]["score"] == b["core_outcome"]["score"] for a, b in core),
        }

    summary = {
        "cases": len(selected), "calls": len(results), "errors": sum("error" in row for row in results),
        "invalid_quote_responses": sum(bool(row.get("invalid_quotes")) for row in results),
        "order_agreement": agreement(order_pairs), "repeat_agreement": agreement(repeat_pairs),
        "reported_tokens": sum(row.get("usage", {}).get("total_tokens", 0) for row in results),
        "seconds": time.perf_counter() - started,
        "boundary": "Agreement is a stability measure, not evidence that either verdict is correct.",
    }
    write_json(output / "summary.json", summary)
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--review", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--per-company", type=int, default=6)
    parser.add_argument("--repetitions", type=int, default=2)
    parser.add_argument("--workers", type=int, default=4)
    run(parser.parse_args())
