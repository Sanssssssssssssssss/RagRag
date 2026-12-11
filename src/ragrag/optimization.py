"""Deterministic feature replay and company-weighted optimization metrics."""

from collections import defaultdict

import numpy as np

from ragrag.metrics import retrieval_metrics

METRICS = ("recall@8", "recall@10", "ndcg@10", "mrr")
BASELINE = {"name": "previous_default", "stage": "advanced", "rewrite": True,
            "rerank": True, "blend": 0.7, "pool_size": 48, "branch_depth": 80,
            "branch_weights": [0.4, 0.35, 0.25], "rrf_k": 30,
            "query_rrf_k": 30, "original_weight": 2.0}


def rank_fusion(branches, weights, k, top_k):
    scores = defaultdict(float)
    for branch, weight in zip(branches, weights, strict=True):
        for rank, page in enumerate(dict.fromkeys(branch), 1):
            scores[page] += weight / (k + rank)
    return sorted(scores, key=lambda key: (-scores[key], key))[:top_k]


def replay_pages(branches, candidate):
    """Same truncation and stable tie ordering as advanced.fuse_candidates."""
    depth, pool = candidate["branch_depth"], candidate["pool_size"]
    active = branches if candidate["rewrite"] else branches[:1]
    fused = [rank_fusion([branch[:depth] for branch in variant],
                         candidate["branch_weights"], candidate["rrf_k"], pool)
             for variant in active]
    return rank_fusion(fused, [candidate["original_weight"]] + [1.] * (len(fused) - 1),
                       candidate["query_rrf_k"], pool)


def result_row(query, pages):
    return {"id": query["id"], "stock_code": query["stock_code"],
            "retrieved_pages": pages, "metrics": retrieval_metrics(pages, query["gold_pages"])}


def summarize(rows):
    companies = defaultdict(list)
    for row in rows:
        companies[row["stock_code"]].append(row)
    per_company = {
        code: {key: float(np.mean([r["metrics"][key] for r in group])) for key in METRICS}
        for code, group in companies.items()
    }
    return {"questions": len(rows), "companies": len(companies),
            **{key: float(np.mean([r["metrics"][key] for r in rows])) for key in METRICS},
            **{f"macro_{key}": float(np.mean([r[key] for r in per_company.values()])) for key in METRICS},
            "per_company": per_company}


def quality_key(summary):
    return (-summary["macro_recall@8"], -summary["macro_ndcg@10"], -summary["macro_mrr"])


def cost_key(candidate):
    # Operational counts, not a dollar or latency estimate.
    return (int(candidate["rewrite"]), candidate["pool_size"] if candidate["rerank"] else 0,
            candidate["branch_depth"])


def pareto_front(summaries):
    def dominates(first, second):
        a, b = first["metrics"], second["metrics"]
        costs_a, costs_b = cost_key(first["candidate"]), cost_key(second["candidate"])
        aa = (-a["macro_recall@8"], -a["macro_ndcg@10"], *costs_a[:2])
        bb = (-b["macro_recall@8"], -b["macro_ndcg@10"], *costs_b[:2])
        return all(x <= y for x, y in zip(aa, bb, strict=True)) and any(
            x < y for x, y in zip(aa, bb, strict=True))
    return [row for row in summaries if not any(dominates(other, row) for other in summaries)]


def paired_company_bootstrap(first, second, seed=20261020, repetitions=5000):
    first = {r["id"]: r for r in first}
    second = {r["id"]: r for r in second}
    if first.keys() != second.keys():
        raise ValueError("Paired bootstrap requires identical questions")
    companies = sorted({row["stock_code"] for row in first.values()})
    rng = np.random.default_rng(seed)
    sampled = rng.integers(0, len(companies), size=(repetitions, len(companies)))
    output = {}
    for metric in METRICS:
        deltas = np.array([
            np.mean([second[key]["metrics"][metric] - row["metrics"][metric]
                     for key, row in first.items() if row["stock_code"] == company])
            for company in companies
        ])
        draws = deltas[sampled].mean(axis=1)
        output[metric] = {"macro_delta": float(deltas.mean()),
                          "ci95": np.percentile(draws, [2.5, 97.5]).tolist()}
    return output
