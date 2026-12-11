"""Experiment-only BM25 query term caps; do not change the serving default."""

import argparse
import functools
import hashlib
import json
import logging
from collections import Counter, defaultdict
from dataclasses import replace

import offline_network

offline_network.block_network()

import numpy as np  # noqa: E402

from ragrag.archive import ArchiveRetriever  # noqa: E402
from ragrag.artifacts import fingerprint, read_jsonl, write_json  # noqa: E402
from ragrag.metrics import retrieval_metrics  # noqa: E402
from ragrag.retrieval import ChineseBM25Retriever, tokens  # noqa: E402
from ragrag.settings import ROOT  # noqa: E402


def run(args):
    output = ROOT / args.output
    output.mkdir(parents=True, exist_ok=False)
    ledger = ROOT / "runs/api-usage.jsonl"
    before = hashlib.sha256(ledger.read_bytes()).hexdigest()
    cases = [r for r in read_jsonl(ROOT / args.cases) if r["kind"] in {"baseline", "irrelevant_template"}]
    original = ChineseBM25Retriever.run
    cap = None

    @functools.wraps(original)
    def capped(self, query, report_id="", top_k=None):
        if cap is None:
            return original(self, query, report_id=report_id, top_k=top_k)
        seen, query_tokens = Counter(), []
        for token in tokens(query):
            if seen[token] < cap:
                query_tokens.append(token)
            seen[token] += 1
        mask = (np.array([doc.meta["report_id"] == report_id for doc in self.documents], dtype=np.float32)
                if report_id else None)
        indices, scores = self.index.retrieve([query_tokens], k=min(top_k or self.top_k, len(self.documents)),
                                             show_progress=False, weight_mask=mask)
        docs = [replace(self.documents[int(i)], score=float(score)) for i, score in zip(indices[0], scores[0])
                if float(score) > 0 and (not report_id or self.documents[int(i)].meta["report_id"] == report_id)]
        return {"documents": docs}

    ChineseBM25Retriever.run = capped
    logging.getLogger("haystack.components.preprocessors.recursive_splitter").setLevel(logging.ERROR)
    runtime = ArchiveRetriever(aliases_path=ROOT / args.aliases, candidate={"rerank": False}, edge_policy="facts")
    write_json(output / "commitment.json", {"cases_hash": fingerprint(cases), "caps": [None, 1, 2],
               "cases_per_arm": len(cases), "boundary": "Exposed development ablation; identical document "
               "indexes, no provider calls, diagnostic adaptation only."})
    rows = []
    try:
        with (output / "results.jsonl").open("w", encoding="utf-8") as stream:
            for n, case in enumerate(cases):
                for cap in ([None, 1, 2] if n % 2 == 0 else [2, 1, None]):
                    error, docs = None, []
                    try:
                        docs = runtime.search(case["question"])
                    except Exception as exc:
                        error = type(exc).__name__
                    row = {"id": case["id"], "kind": case["kind"], "cap": cap, "error": error,
                           "ranking_hash": fingerprint([(d.meta["page_id"], d.score) for d in docs]),
                           "metrics": retrieval_metrics([d.meta["page_id"] for d in docs], case["gold_pages"])}
                    rows.append(row)
                    stream.write(json.dumps(row) + "\n")
                if (n + 1) % 100 == 0:
                    stream.flush()
                    print(json.dumps({"completed_cases": n+1, "total": len(cases)}), flush=True)
    finally:
        runtime.close()
        ChineseBM25Retriever.run = original
    groups = defaultdict(list)
    control = {r["id"]: r for r in rows if r["cap"] is None}
    for row in rows:
        groups[f"{row['kind']}:cap={row['cap']}"] .append(row)
    result = {"groups": {key: {"cases": len(group), "errors": sum(bool(r["error"]) for r in group),
                              "recall@8": float(np.mean([r["metrics"]["recall@8"] for r in group])),
                              "ranking_changed": sum(r["ranking_hash"] != control[r["id"]]["ranking_hash"]
                                                     for r in group)} for key, group in groups.items()},
              "network_attempts": offline_network.ATTEMPTS,
              "api_usage_unchanged": before == hashlib.sha256(ledger.read_bytes()).hexdigest()}
    write_json(output / "summary.json", result)
    print(json.dumps(result), flush=True)
    assert result["api_usage_unchanged"] and not result["network_attempts"]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", required=True)
    p.add_argument("--cases", default="runs/query-robustness-20261021/fixed-v1/cases.jsonl")
    p.add_argument("--aliases", default="runs/longrun-20261021/archive-aliases-v6/aliases.json")
    run(p.parse_args())
