"""Fit ranking weights on stored training scores without additional model calls."""

import argparse
import json

from haystack import Document

from ragrag.artifacts import read_jsonl, write_json
from ragrag.metrics import retrieval_metrics
from ragrag.settings import ROOT


def replay(name):
    root = ROOT / "runs" / name
    summaries = []
    for variant in ("rerank", "rewrite_rerank"):
        rows = read_jsonl(root / variant / "train.jsonl")
        for step in range(21):
            blend = step / 20
            metrics = []
            for row in rows:
                docs = [Document.from_dict(value) for value in row["documents"]]
                docs.sort(key=lambda doc: doc.meta["candidate_rank"])
                relevance_order = sorted(range(len(docs)), key=lambda i: (-docs[i].meta["rerank_score"], i))
                ranks = {index: rank for rank, index in enumerate(relevance_order, 1)}
                order = sorted(range(len(docs)), key=lambda i: (
                    -((1 - blend) / (10 + ranks[i]) + blend / (10 + i + 1)), docs[i].id,
                ))
                metrics.append(retrieval_metrics([docs[i].meta["page_id"] for i in order], row["gold_pages"]))
            summaries.append({
                "variant": variant, "blend": blend,
                **{key: sum(row[key] for row in metrics) / len(metrics)
                   for key in ("recall@8", "recall@10", "ndcg@10")},
            })
    summaries.sort(key=lambda row: (-row["recall@8"], -row["ndcg@10"]))
    write_json(root / "training-weight-grid.json", summaries)
    print(json.dumps(summaries[:12], indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True)
    replay(parser.parse_args().name)
