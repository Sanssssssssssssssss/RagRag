"""Train-only parameter search over frozen lexical retrieval branch features."""

import argparse
import json
import logging
import time

import numpy as np

from ragrag.advanced import fuse_candidates
from ragrag.artifacts import fingerprint, read_jsonl, write_json, write_jsonl
from ragrag.cleaning import build_chunks
from ragrag.optimization import BASELINE, quality_key, replay_pages, result_row, summarize
from ragrag.settings import ROOT
from ragrag.structure import parent_page_map, structured_chunks


def run(args):
    output = ROOT / args.output
    output.mkdir(parents=True, exist_ok=False)
    source = ROOT / args.features
    data = ROOT / "data/prepared/cfqa-v4"
    queries = read_jsonl(data / "train.jsonl")
    pages = read_jsonl(data / "pages.jsonl")
    commitment = json.loads((source / "commitment.json").read_text(encoding="utf-8"))
    plans = json.loads((source / "plans.json").read_text(encoding="utf-8"))
    if any(plan.get("error") for plan in plans.values()):
        raise ValueError("Resolve and preserve query-plan failures before using this complete-feature sweep")
    if commitment["query_hash"] != fingerprint(queries) or commitment["corpus_hash"] != fingerprint(pages):
        raise ValueError("Frozen feature corpus or query set changed")
    logging.getLogger("haystack.components.preprocessors.recursive_splitter").setLevel(logging.ERROR)
    clean, _ = build_chunks(pages, {"clean": True, "chunk_chars": 800, "overlap": 120})
    documents, banks, feature_rows, parents = {}, {}, {}, {}
    for policy in ("legacy", "strict"):
        structured, annotated, _ = structured_chunks(pages, context_policy=policy)
        parents[policy] = parent_page_map(annotated)
        documents[policy] = {doc.id: doc for doc in [*clean, *structured, *parents[policy].values()]}
        feature_rows[policy] = {row["id"]: row for row in read_jsonl(source / f"{policy}-features.jsonl")}
        banks[policy] = {
            row["id"]: [[[documents[policy][identifier].meta["page_id"] for identifier in branch]
                         for branch in variant] for variant in row["branches"]]
            for row in feature_rows[policy].values()}
    checks = []
    for policy in banks:
        for rewrite in (False, True):
            name = f"{policy}_{'rewrite' if rewrite else 'original'}"
            actual = {row["id"]: row for row in read_jsonl(source / name / "train.jsonl")}
            for query in queries:
                replay = replay_pages(banks[policy][query["id"]], {**BASELINE, "rewrite": rewrite})
                if replay != actual[query["id"]]["retrieved_pages"]:
                    raise ValueError(f"Feature replay disagrees with frozen serving path: {name}/{query['id']}")
            checks.append({"control": name, "matched_queries": len(queries)})
    write_json(output / "replay-verification.json", checks)
    rng = np.random.default_rng(20261021)
    proposals = []
    for policy in banks:
        for rewrite in (False, True):
            proposals.append({**BASELINE, "policy": policy, "rewrite": rewrite, "rerank": False,
                              "name": f"{policy}_{'rewrite' if rewrite else 'original'}"})
    for number in range(args.trials):
        policy = str(rng.choice(["legacy", "strict"]))
        proposals.append({
            **BASELINE, "name": f"random_{number:03d}", "policy": policy, "rerank": False,
            "rewrite": bool(rng.integers(2)), "branch_depth": int(rng.choice([20, 40, 60, 80])),
            "branch_weights": rng.dirichlet([.7, .7, .7]).tolist(),
            "rrf_k": int(rng.choice([10, 20, 30, 60])), "query_rrf_k": int(rng.choice([10, 30, 60])),
            "original_weight": float(rng.choice([1, 2, 3, 5])), "pool_size": 48,
        })
    write_json(output / "commitment.json", {
        "feature_commitment_hash": fingerprint(commitment), "proposal_hash": fingerprint(proposals),
        "trials": len(proposals), "seed": 20261021,
        "selection": "Train company-macro Recall@8, then NDCG@10, then MRR. Keep best per metadata policy.",
        "boundary": "Lexical diagnostic only. No new embedding requests. No dev or test labels used.",
    })
    write_json(output / "proposals.json", proposals)
    started = time.perf_counter()
    trials = []
    for candidate in proposals:
        rows = [result_row(query, replay_pages(banks[candidate["policy"]][query["id"]], candidate))
                for query in queries]
        trials.append({"candidate": candidate, "metrics": summarize(rows)})
    ranked = sorted(trials, key=lambda trial: quality_key(trial["metrics"]))
    chosen = [next(trial for trial in ranked if trial["candidate"]["policy"] == policy)
              for policy in ("legacy", "strict")]
    write_jsonl(output / "trials.jsonl", trials)
    write_json(output / "selection.json", {"selected": chosen, "seconds": time.perf_counter() - started})
    for trial in chosen:
        candidate = trial["candidate"]
        policy = candidate["policy"]
        rows = []
        for query in queries:
            feature = feature_rows[policy][query["id"]]
            branches = [[[documents[policy][identifier] for identifier in branch]
                         for branch in variant] for variant in feature["branches"]]
            ranked_documents = fuse_candidates(branches, parents[policy], candidate)
            page_ids = [doc.meta["page_id"] for doc in ranked_documents]
            if page_ids != replay_pages(banks[policy][query["id"]], candidate):
                raise ValueError("Selected candidate differs between replay and document reconstruction")
            rows.append({**result_row(query, page_ids), "question": query["question"],
                         "gold_pages": query["gold_pages"], "documents": [doc.to_dict() for doc in ranked_documents]})
        write_jsonl(output / candidate["name"] / "train.jsonl", rows)
    print(json.dumps({"trials": len(trials), "seconds": time.perf_counter() - started,
                      "selected": [{**trial["candidate"], "macro_recall@8": trial["metrics"]["macro_recall@8"],
                                    "recall@8": trial["metrics"]["recall@8"]} for trial in chosen]}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--features", default="runs/longrun-20261021/lexical-train-v2")
    parser.add_argument("--output", default="runs/longrun-20261021/lexical-sweep-v1")
    parser.add_argument("--trials", type=int, default=256)
    run(parser.parse_args())
