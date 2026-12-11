"""Company-clustered summaries of source-only paired preferences, never accuracy."""

import argparse
import json
import re
from collections import Counter, defaultdict

import numpy as np

from ragrag.artifacts import fingerprint, read_jsonl, write_json
from ragrag.settings import ROOT


def summarize(rows, draws):
    by_question = defaultdict(list)
    bounded_questions = defaultdict(list)
    counts = Counter(row["status"] for row in rows)
    for row in rows:
        if row["status"] in {"second", "first", "tie", "identical"}:
            by_question[(row["stock_code"], row["question_id"])].append(row["score"])
            bounds = (row["score"], row["score"])
        else:
            bounds = (-1, 1)
        bounded_questions[(row["stock_code"], row["question_id"])].append(bounds)
    companies = defaultdict(list)
    for (code, _), scores in by_question.items():
        companies[code].append(float(np.mean(scores)))
    values = np.array([np.mean(scores) for _, scores in sorted(companies.items())], dtype=float)
    result = {
        "pair_observations": len(rows), "statuses": dict(counts), "scored_unique_questions": len(by_question),
        "companies": len(companies), "per_company_net_preference": {
            code: {"questions": len(scores), "mean": float(np.mean(scores))}
            for code, scores in sorted(companies.items())},
        "repeated_question_count": sum(len(scores) > 1 for scores in by_question.values()),
        "repeated_questions_with_opposite_winners": sum(
            1 in scores and -1 in scores for scores in by_question.values()),
        "repeated_questions_with_same_verdict": sum(
            len(scores) > 1 and len(set(scores)) == 1 for scores in by_question.values()),
    }
    if len(values):
        rng = np.random.default_rng(20261021)
        bootstrap = values[rng.integers(0, len(values), size=(draws, len(values)))].mean(axis=1)
        result.update(company_macro_net_preference=float(values.mean()),
                      company_bootstrap_95_interval=np.quantile(bootstrap, [.025, .975]).tolist())
    bounded_companies = defaultdict(list)
    for (code, _), bounds in bounded_questions.items():
        bounded_companies[code].append(np.mean(bounds, axis=0))
    if bounded_companies:
        bounds = np.array([np.mean(values, axis=0) for _, values in sorted(bounded_companies.items())])
        rng = np.random.default_rng(20261021)
        sample = rng.integers(0, len(bounds), size=(draws, len(bounds)))
        boot = bounds[sample].mean(axis=1)
        result["missing_observation_sensitivity"] = {
            "inventory_questions": len(bounded_questions), "inventory_companies": len(bounded_companies),
            "company_macro_bounds": bounds.mean(axis=0).tolist(),
            "company_bootstrap_95_envelope": [float(np.quantile(boot[:, 0], .025)),
                                             float(np.quantile(boot[:, 1], .975))],
            "assumption": "Every excluded pair is independently assigned delta -1 or +1; "
                          "all declared questions and companies remain in the denominator.",
        }
    return result


def core_outcome(judged, mapping, first, second):
    """Separate supported core resolution from a judge's stylistic preference."""
    if set(mapping.values()) != {first, second}:
        raise ValueError("Anonymous labels do not match the compared arms")
    # The request defines exactly A/B; providers sometimes add metadata inside
    # "answers". Preserve that raw response, but never treat metadata as an arm.
    verdicts = {mapping[label]: judged["answers"][label] for label in ("A", "B")}
    if any(value["resolution"] == "undetermined" for value in verdicts.values()):
        return {"status": "undetermined"}
    good = {arm: verdicts[arm]["resolution"] in {"answered", "appropriate_abstention"}
            and verdicts[arm]["supported"] is True for arm in (first, second)}
    delta = int(good[second]) - int(good[first])
    return {"status": "second" if delta > 0 else "first" if delta < 0 else "tie", "score": delta,
            "first_supported_resolution": good[first], "second_supported_resolution": good[second]}


def summarize_core(rows, draws):
    core_rows = [
        {"question_id": row["question_id"], "stock_code": row["stock_code"],
         **row.get("core_outcome", {"status": row["status"]})}
        for row in rows
    ]
    result = summarize(core_rows, draws)
    if "company_macro_net_preference" in result:
        result["company_macro_supported_resolution_delta"] = result.pop("company_macro_net_preference")
    result["per_company_supported_resolution_delta"] = result.pop("per_company_net_preference")
    result["first_supported_resolutions_in_reviewed_pairs"] = sum(
        row.get("first_supported_resolution", False) for row in core_rows)
    result["second_supported_resolutions_in_reviewed_pairs"] = sum(
        row.get("second_supported_resolution", False) for row in core_rows)
    result["both_failed_in_reviewed_pairs"] = sum(
        row.get("first_supported_resolution") is False and row.get("second_supported_resolution") is False
        for row in core_rows)
    return result


def run(args):
    review, answers = ROOT / args.review, ROOT / args.answers
    output = ROOT / args.output
    if output.exists():
        raise FileExistsError("Preserve the existing review summary")
    comparison_path = review / "comparisons.json"
    if comparison_path.exists():
        comparisons = json.loads(comparison_path.read_text(encoding="utf-8"))
        comparison_source = "recorded_comparisons"
    else:
        if not args.pairs:
            raise ValueError("Legacy reviews require explicit original --pairs; names are never inferred")
        pairs = [pair.split(",") for pair in args.pairs]
        if any(len(pair) != 2 for pair in pairs):
            raise ValueError("Each legacy pair needs exactly two arm names")
        comparisons = {f"{second}_vs_{first}".replace("/", "__"): {"first": first, "second": second}
                       for first, second in pairs}
        if len(comparisons) != len(pairs):
            raise ValueError("Duplicate legacy comparisons")
        comparison_source = "explicit_original_pairs_for_legacy_review"
    mappings = json.loads((review / "mapping.json").read_text(encoding="utf-8"))
    cases = read_jsonl(review / "cases.jsonl")
    results = read_jsonl(review / "results.jsonl")
    by_id = {row["id"]: row for row in results}
    if len(by_id) != len(results) or set(by_id) != {case["id"] for case in cases}:
        raise ValueError("Source review must be complete and contain unique case IDs")
    if any(key.split("/", 1)[0] not in comparisons for key in by_id):
        raise ValueError("A recorded review belongs to an undeclared comparison")
    grouped, summaries, observations = defaultdict(list), {}, []
    arm_cache = {}
    for comparison, metadata in comparisons.items():
        first, second = metadata["first"], metadata["second"]
        for arm in (first, second):
            if arm not in arm_cache:
                path = (answers / arm / "answers.jsonl").resolve()
                if not path.is_relative_to(answers.resolve()):
                    raise ValueError("Arm path escaped the answer directory")
                records = read_jsonl(path)
                arm_cache[arm] = {row["id"]: row for row in records}
                if len(arm_cache[arm]) != len(records):
                    raise ValueError("Duplicate generation IDs")
        if set(arm_cache[first]) != set(arm_cache[second]):
            raise ValueError("Arm question inventories differ")
        rows = []
        for identifier, a in arm_cache[first].items():
            b = arm_cache[second][identifier]
            if a["stock_code"] != b["stock_code"] or a["question"] != b["question"]:
                raise ValueError("Paired question identity mismatch")
            row = {"comparison": comparison, "question_id": identifier, "stock_code": a["stock_code"]}
            if any(x.get("error") or x.get("parse_error") for x in (a, b)):
                row["status"] = "generation_failure"
            elif a["answer"] == b["answer"]:
                row.update(status="identical", score=0, core_outcome={"status": "identical", "score": 0})
            else:
                key = f"{comparison}/{identifier}"
                judged = by_id[key]
                if judged.get("error"):
                    row["status"] = "review_error"
                elif judged.get("invalid_quotes"):
                    row["status"] = "invalid_source_quote"
                else:
                    row["core_outcome"] = core_outcome(judged, mappings[key], first, second)
                    winner = mappings[key].get(judged["winner"], judged["winner"])
                    if winner == second:
                        row.update(status="second", score=1)
                    elif winner == first:
                        row.update(status="first", score=-1)
                    elif winner == "tie":
                        row.update(status="tie", score=0)
                    else:
                        row["status"] = "uncertain"
            rows.append(row)
        summaries[comparison] = {"first": first, "second": second, **summarize(rows, args.draws),
                                 "supported_core_resolution": summarize_core(rows, args.draws)}
        first_profile, second_profile = (re.sub(r"/r\d+$", "", arm) for arm in (first, second))
        family = f"{second_profile}_vs_{first_profile}"
        grouped[family].extend(rows)
        observations.extend(rows)
    write_json(output, {
        "review": args.review, "answers": args.answers, "results_hash": fingerprint(results),
        "comparison_source": comparison_source,
        "answer_hashes": {arm: fingerprint(list(rows.values())) for arm, rows in arm_cache.items()},
        "bootstrap_draws": args.draws, "comparisons": summaries,
        "repetition_groups": {name: summarize(rows, args.draws) for name, rows in grouped.items()},
        "supported_core_resolution_groups": {name: summarize_core(rows, args.draws) for name, rows in grouped.items()},
        "observations": observations,
        "boundary": "Supplementary same-model source preference, not factual accuracy. Invalid quotations, "
                    "review failures, uncertain verdicts and generation failures are excluded from scored means "
                    "and counted separately. Identical answers count as ties. Repeated verdicts are averaged per "
                    "question, questions per company, then companies equally; intervals resample companies. "
                    "Core resolution separately requires answered or appropriate_abstention plus supported=true; "
                    "both acceptable answers have zero core delta even when the judge prefers one. Identical answers "
                    "have zero paired delta but unknown absolute correctness. This remains same-model assessment. "
                    "Selected trials and repeated tuning invalidate a confirmatory interpretation of these intervals.",
    })
    print(json.dumps({name: {
        "preference": {key: value for key, value in summarize(rows, args.draws).items()
                       if key != "per_company_net_preference"},
        "core_resolution": {key: value for key, value in summarize_core(rows, args.draws).items()
                            if key != "per_company_supported_resolution_delta"},
    } for name, rows in grouped.items()}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--review", required=True)
    parser.add_argument("--answers", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--draws", type=int, default=10000)
    parser.add_argument("--pairs", nargs="+", help="Explicit original pairs only for legacy reviews without comparisons.json")
    run(parser.parse_args())
