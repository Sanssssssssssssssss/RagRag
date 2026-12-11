"""Deterministic page retrieval and answer metrics with explicit units."""

import math
import re
from collections import Counter

import numpy as np


def ranked_unique_pages(documents) -> list[str]:
    return list(dict.fromkeys(doc.meta["page_id"] for doc in documents))


def retrieval_metrics(predicted_pages: list[str], gold_pages: list[str], ks=(3, 5, 8, 10, 20)) -> dict:
    gold = set(gold_pages)
    if not gold:
        raise ValueError("Retrieval evaluation requires at least one relevant page")
    predicted = list(dict.fromkeys(predicted_pages))
    relevant_ranks = [rank for rank, page in enumerate(predicted, 1) if page in gold]
    metrics = {"mrr": 1 / relevant_ranks[0] if relevant_ranks else 0.0}
    for k in ks:
        hits = sum(page in gold for page in predicted[:k])
        dcg = sum(1 / math.log2(rank + 1) for rank in relevant_ranks if rank <= k)
        ideal = sum(1 / math.log2(rank + 1) for rank in range(1, min(k, len(gold)) + 1))
        metrics.update({
            f"recall@{k}": hits / len(gold), f"hit@{k}": float(hits > 0),
            f"precision@{k}": hits / k, f"ndcg@{k}": dcg / ideal,
            f"all_evidence@{k}": float(hits == len(gold)),
        })
    return metrics


def aggregate_retrieval(rows: list[dict]) -> dict:
    if not rows:
        raise ValueError("Cannot evaluate an empty query set")
    metrics = {key: float(np.mean([row["metrics"][key] for row in rows]))
               for key in rows[0]["metrics"]}
    times = [row["retrieval_ms"] for row in rows]
    return {"questions": len(rows), **metrics,
            "retrieval_p50_ms": float(np.percentile(times, 50)),
            "retrieval_p95_ms": float(np.percentile(times, 95)),
            "errors": sum(bool(row.get("error")) for row in rows)}


def answer_metrics(answer: str, reference: str, citations: list[str], gold_pages: list[str]) -> dict:
    def clean(value):
        return re.sub(r"[\W_]+", "", value).lower()
    pred, gold = clean(answer), clean(reference)
    overlap = sum((Counter(pred) & Counter(gold)).values())
    precision = overlap / len(pred) if pred else 0.0
    recall = overlap / len(gold) if gold else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    cited, evidence = set(citations), set(gold_pages)
    return {
        "character_f1": f1, "exact_match": float(pred == gold),
        "citation_page_precision": len(cited & evidence) / len(cited) if cited else 0.0,
        "citation_page_recall": len(cited & evidence) / len(evidence) if evidence else 0.0,
    }
