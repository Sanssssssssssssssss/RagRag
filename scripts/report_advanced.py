"""Summarize the new benchmark with company-clustered paired uncertainty."""

import argparse
import json
from collections import Counter, defaultdict

import numpy as np

from ragrag.artifacts import read_jsonl, write_json
from ragrag.settings import ROOT


def summarize(name):
    root = ROOT / "runs" / name
    commitment = json.loads((root / "commitment.json").read_text(encoding="utf-8"))
    selection = json.loads((root / "selection.json").read_text(encoding="utf-8"))
    results = json.loads((root / "holdout-summary.json").read_text(encoding="utf-8"))
    questions = read_jsonl(ROOT / "data/prepared" / commitment["config"]["dataset"] / "test.jsonl")
    company = {row["id"]: row["stock_code"] for row in questions}
    winner = selection["candidate"]["name"]
    rows = {candidate: {row["id"]: row for row in read_jsonl(root / candidate / "test.jsonl")}
            for candidate in results}
    comparisons = {}
    rng = np.random.default_rng(20261020)
    groups = sorted(set(company.values()))
    for control in results:
        if control == winner:
            continue
        comparison = {}
        for metric in ("recall@8", "recall@10", "ndcg@10", "mrr"):
            delta = {key: rows[winner][key]["metrics"][metric] - rows[control][key]["metrics"][metric]
                     for key in company}
            grouped = [[delta[key] for key in company if company[key] == code] for code in groups]
            samples = []
            for draw in rng.integers(0, len(groups), size=(5000, len(groups))):
                sample = [value for index in draw for value in grouped[index]]
                samples.append(float(np.mean(sample)))
            comparison[metric] = {
                "delta": float(np.mean(list(delta.values()))),
                "company_bootstrap_95ci": np.percentile(samples, [2.5, 97.5]).tolist(),
                "improved": sum(value > 0 for value in delta.values()),
                "regressed": sum(value < 0 for value in delta.values()),
            }
        comparisons[control] = comparison
    answers = {}
    for path in root.glob("*/answers.jsonl"):
        all_rows = read_jsonl(path)
        valid = [row for row in all_rows if not row.get("error")]
        answer = {
            "samples": len(all_rows), "errors": len(all_rows) - len(valid),
            "parse_errors": sum(bool(row.get("parse_error")) for row in valid),
            "invalid_citations": sum(bool(row.get("invalid_citations")) for row in valid),
            "abstentions": sum(bool(row.get("abstain")) for row in valid),
            "truncated_outputs": sum(row.get("finish_reason") == "length" for row in valid),
            "generation_p50_ms": float(np.percentile([row["generation_ms"] for row in valid], 50)),
            "generation_p95_ms": float(np.percentile([row["generation_ms"] for row in valid], 95)),
            "generation_max_ms": max(row["generation_ms"] for row in valid),
            "metrics": {key: sum(row["metrics"][key] for row in valid) / len(all_rows)
                        for key in valid[0]["metrics"]},
            "total_tokens": sum(row["usage"].get("total_tokens", 0) for row in valid),
        }
        judge = path.with_name("judge-summary.json")
        if judge.exists():
            answer["judge"] = json.loads(judge.read_text(encoding="utf-8"))
        answers[path.parent.name] = answer
    by_company = []
    for code in groups:
        ids = [key for key in company if company[key] == code]
        example = next(row for row in questions if row["stock_code"] == code)
        by_company.append({
            "stock_code": code, "company": example["company"], "questions": len(ids),
            "retrieval": {
                candidate: {
                    metric: float(np.mean([rows[candidate][key]["metrics"][metric] for key in ids]))
                    for metric in ("recall@8", "recall@10", "ndcg@10")
                } for candidate in results
            },
        })
    ledger = read_jsonl(ROOT / "runs/api-usage.jsonl")
    cutoff = next(row["time"] for row in ledger if row["kind"] == "deepseek_probe")
    usage = defaultdict(Counter)
    for row in ledger:
        if row["time"] < cutoff:
            continue
        target = usage[row["kind"]]
        target["records"] += 1
        target["errors"] += row.get("status") == "error"
        for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
            target[key] += row.get("usage", {}).get(key, 0) or 0
        target["reasoning_tokens"] += (row.get("usage", {}).get("completion_tokens_details") or {}).get(
            "reasoning_tokens", 0,
        ) or 0
    report = {
        "run": name, "selected": winner, "models": commitment["models"],
        "test_companies": len(groups), "test_questions": len(questions), "retrieval": results,
        "paired_company_comparisons": comparisons, "answers": answers, "by_company": by_company,
        "usage_since_deepseek_switch": {key: dict(value) for key, value in usage.items()},
        "limitations": [
            "Source labels can be ambiguous or mismatched; raw metrics retain all questions.",
            "Same-model judge is supplementary; character F1 and citation-page metrics are reported separately.",
            "Only explicit-company/year questions and extracted annual-report TXT are covered.",
            "Rerank caching and prefetched query plans mean sweep latency is not cold online latency.",
            "Failed generator calls can raise before usage is recorded; token totals are known usage, not billing reconciliation.",
        ],
    }
    recovery_root = root / "answer-recovery"
    if (recovery_root / "manifest.json").exists():
        report["bounded_recovery"] = {
            "manifest": json.loads((recovery_root / "manifest.json").read_text(encoding="utf-8")),
            "answers": {},
        }
        for path in recovery_root.glob("*/answers.jsonl"):
            recovered = read_jsonl(path)
            valid = [row for row in recovered if not row.get("error")]
            result = {
                "samples": len(recovered), "errors": len(recovered) - len(valid),
                "parse_errors": sum(bool(row.get("parse_error")) for row in valid),
                "invalid_citations": sum(bool(row.get("invalid_citations")) for row in valid),
                "abstentions": sum(bool(row.get("abstain")) for row in valid),
                "metrics": {key: sum(row["metrics"][key] for row in valid) / len(recovered)
                            for key in valid[0]["metrics"]},
            }
            judge_path = path.with_name("judge-summary.json")
            if judge_path.exists():
                result["judge"] = json.loads(judge_path.read_text(encoding="utf-8"))
            report["bounded_recovery"]["answers"][path.parent.name] = result
    write_json(root / "evaluation-summary.json", report)
    failures = []
    for key in company:
        if rows[winner][key]["metrics"]["recall@8"] < rows["old_hybrid"][key]["metrics"]["recall@8"]:
            failures.append({
                "id": key, "question": rows[winner][key]["question"], "gold_pages": rows[winner][key]["gold_pages"],
                "old_top8": rows["old_hybrid"][key]["retrieved_pages"][:8],
                "new_top8": rows[winner][key]["retrieved_pages"][:8],
                "trace": rows[winner][key]["trace"],
            })
    write_json(root / "regressions.json", failures)
    compact = {key: report[key] for key in ("selected", "test_companies", "test_questions", "answers")}
    compact["retrieval"] = {key: {metric: row[metric] for metric in
                                     ("recall@8", "recall@10", "ndcg@10", "mrr")} for key, row in results.items()}
    compact["paired_company_comparisons"] = comparisons
    compact["usage_since_deepseek_switch"] = report["usage_since_deepseek_switch"]
    if "bounded_recovery" in report:
        compact["bounded_recovery"] = report["bounded_recovery"]
    print(json.dumps(compact, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True)
    summarize(parser.parse_args().name)
