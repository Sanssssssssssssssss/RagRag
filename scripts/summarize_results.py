"""Summarize frozen receipts; never select parameters from holdout outcomes."""

import argparse
import json
from collections import Counter, defaultdict

import numpy as np

from ragrag.artifacts import read_jsonl, write_json
from ragrag.settings import ROOT


def answer_summary(path):
    rows = read_jsonl(path)
    valid = [row for row in rows if not row.get("error")]
    result = {
        "samples": len(rows), "errors": len(rows) - len(valid),
        "abstentions": sum(bool(row.get("abstain")) for row in valid),
        "parse_errors": sum(bool(row.get("parse_error")) for row in valid),
        "answers_with_invalid_citations": sum(bool(row.get("invalid_citations")) for row in valid),
        "answers_without_citations": sum(not row.get("citations") for row in valid),
        "truncated_context_pages": sum(len(row.get("truncated_context_pages", [])) for row in valid),
        "length_finishes": sum(row.get("finish_reason") == "length" for row in valid),
        "generation_p50_ms": float(np.percentile([row["generation_ms"] for row in valid], 50)),
        "generation_p95_ms": float(np.percentile([row["generation_ms"] for row in valid], 95)),
        "context_gold_page_recall": float(np.mean([
            len(set(row["context_page_ids"]) & set(row["gold_pages"])) / len(set(row["gold_pages"]))
            for row in valid
        ])),
        "tokens": dict(sum((Counter({key: row["usage"].get(key, 0)
                                    for key in ("prompt_tokens", "completion_tokens", "total_tokens")})
                           for row in valid), Counter())),
        "metrics": {key: sum(row["metrics"][key] for row in valid) / len(rows)
                    for key in valid[0]["metrics"]} if valid else {},
    }
    judge = path.with_name("judge-summary.json")
    if judge.exists():
        result["supplementary_model_judge"] = json.loads(judge.read_text(encoding="utf-8"))
    return result


def summarize(name: str):
    root = ROOT / "runs" / name
    selection = json.loads((root / "selection.json").read_text(encoding="utf-8"))
    baseline, candidate = selection["baseline"]["name"], selection["candidate"]["name"]
    rows = {key: {row["id"]: row for row in read_jsonl(root / key / "test.jsonl")}
            for key in {baseline, candidate}}
    ids = sorted(rows[baseline])
    if set(ids) != set(rows[candidate]):
        raise ValueError("Paired test IDs differ")
    rng = np.random.default_rng(20261020)
    deltas = {}
    for metric in ("recall@10", "ndcg@10", "recall@20", "mrr"):
        delta = np.array([rows[candidate][key]["metrics"][metric] -
                          rows[baseline][key]["metrics"][metric] for key in ids])
        bootstrap = rng.choice(delta, size=(10000, len(delta)), replace=True).mean(axis=1)
        deltas[metric] = {
            "mean": float(delta.mean()), "query_bootstrap_95ci": np.percentile(bootstrap, [2.5, 97.5]).tolist(),
            "improved_queries": int((delta > 0).sum()), "regressed_queries": int((delta < 0).sum()),
            "unchanged_queries": int((delta == 0).sum()),
        }
    ledger = defaultdict(Counter)
    for row in read_jsonl(ROOT / "runs/api-usage.jsonl"):
        target = ledger[row["kind"]]
        target["records"] += 1
        target["errors"] += row.get("status") == "error"
        for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
            target[key] += row.get("usage", {}).get(key, 0) or 0
        target["embedded_texts"] += row.get("texts", 0)
    result = {
        "run": name, "baseline": baseline, "candidate": candidate,
        "dev": selection["dev"],
        "test": json.loads((root / "holdout-summary.json").read_text(encoding="utf-8")),
        "paired_deltas": deltas,
        "bootstrap_caveat": "Query resampling ignores company clustering; only two test companies. Descriptive, not a population significance claim.",
        "answers": {key: answer_summary(root / key / "answers.jsonl") for key in {baseline, candidate}},
        "ledger_all_runs": {key: dict(value) for key, value in ledger.items()},
        "ledger_caveat": "SDK result records, not HTTP attempts. Add 4 embedding tokens from the initial successful probe outside this ledger; currency cost not calculated.",
        "promotion": "No production promotion; retain baseline because held-out Recall@10 regressed."
        if deltas["recall@10"]["mean"] < 0 else "Offline candidate only; broader validation required.",
    }
    write_json(root / "evaluation-summary.json", result)
    diagnostics = [{
        "id": key, "question": rows[baseline][key]["question"],
        "gold_pages": rows[baseline][key]["gold_pages"],
        "baseline_top10": rows[baseline][key]["retrieved_pages"][:10],
        "candidate_top10": rows[candidate][key]["retrieved_pages"][:10],
        "baseline_recall10": rows[baseline][key]["metrics"]["recall@10"],
        "candidate_recall10": rows[candidate][key]["metrics"]["recall@10"],
    } for key in ids if rows[candidate][key]["metrics"]["recall@10"] <
       rows[baseline][key]["metrics"]["recall@10"]]
    write_json(root / "holdout-regressions.json", diagnostics)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True)
    summarize(parser.parse_args().name)
