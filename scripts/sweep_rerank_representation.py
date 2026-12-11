"""Controlled rerank input and candidate-depth sweep on training companies."""

import argparse
import json
import logging
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed

from haystack import Document

from ragrag.advanced import fuse_candidates
from ragrag.archive import ArchiveRetriever
from ragrag.artifacts import fingerprint, read_jsonl, write_json, write_jsonl
from ragrag.optimization import paired_company_bootstrap, quality_key, result_row, summarize
from ragrag.reranking import CachedReranker, blend_ranks
from ragrag.settings import ROOT

REPRESENTATIONS = {"legacy2200": ("legacy", 2200), "head2200": ("head", 2200),
                   "head3000": ("head", 3000), "windows2200": ("query_windows", 2200)}
BLENDS = [0., .3, .5, .7, .9, 1.]
POOLS = {"control48": (80, 48), "expanded96": (160, 96)}


def run(args):
    output = ROOT / args.output
    output.mkdir(parents=True, exist_ok=False)
    queries = read_jsonl(ROOT / "data/prepared/cfqa-v4/train.jsonl")
    if args.per_company:
        groups = defaultdict(list)
        for query in sorted(queries, key=lambda q: fingerprint(["representation-pilot-v1", q["id"]])):
            groups[query["stock_code"]].append(query)
        queries = [query for code in sorted(groups) for query in groups[code][:args.per_company]]
    queries.sort(key=lambda q: (q["stock_code"], q["id"]))
    modes = {name: REPRESENTATIONS[name] for name in args.arms.split(",")}
    logging.getLogger("haystack.components.preprocessors.recursive_splitter").setLevel(logging.ERROR)
    runtime = ArchiveRetriever(aliases_path=ROOT / args.aliases,
                               candidate={"branch_depth": 160, "pool_size": 96, "rerank": False})
    write_json(output / "commitment.json", {
        "queries": len(queries), "query_hash": fingerprint(queries), "per_company": args.per_company,
        "representations": modes, "pools": POOLS, "blends": BLENDS, "candidate": runtime.candidate,
        "source_alias_hash": fingerprint(runtime.archive.alias_manifest),
        "boundary": "Training-only, company-balanced pilot if capped. Same source and branch features across "
                    "representations. Character budgets are not tokenizer counts. No QA labels enter retrieval "
                    "or reranking inputs; labels are used only for scoring. Retained provider caches.",
    })
    features = []
    try:
        with (output / "features.jsonl").open("w", encoding="utf-8") as stream:
            for number, query in enumerate(queries, 1):
                rid = runtime.archive.resolve(query["question"])
                if not rid:
                    raise ValueError("The original question did not resolve to a unique report")
                loaded, _ = runtime._load(rid)
                branches = loaded.system.recall_branches(query["question"], report_id=rid)
                pools = {}
                for label, (depth, size) in POOLS.items():
                    candidate = {**runtime.candidate, "branch_depth": depth, "pool_size": size}
                    pools[label] = [doc.to_dict() for doc in fuse_candidates(
                        branches, loaded.system.parents, candidate)]
                feature = {"query": query, "source_sha256": loaded.source_audit["sha256"], "pools": pools}
                features.append(feature)
                stream.write(json.dumps(feature, ensure_ascii=False) + "\n")
                stream.flush()
                if number % 20 == 0:
                    print(json.dumps({"retrieval_features": number, "total": len(queries)}), flush=True)
    finally:
        runtime.close()
    clients = {name: CachedReranker(text_mode=mode, text_limit=limit)
               for name, (mode, limit) in modes.items()}

    def score(feature, name):
        query = feature["query"]
        result = {"id": query["id"], "representation": name, "pools": {}}
        try:
            # The larger pool fills reusable pair scores before the control.
            for pool in ("expanded96", "control48"):
                docs = [Document.from_dict(doc) for doc in feature["pools"][pool]]
                result["pools"][pool] = clients[name].scores(query["question"], docs)
        except Exception as error:
            result["error"] = type(error).__name__
        return result

    scored = {}
    try:
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            jobs = [executor.submit(score, feature, name) for feature in features for name in modes]
            with (output / "scores.jsonl").open("w", encoding="utf-8") as stream:
                for number, future in enumerate(as_completed(jobs), 1):
                    result = future.result()
                    scored[(result["id"], result["representation"])] = result
                    stream.write(json.dumps(result, ensure_ascii=False) + "\n")
                    stream.flush()
                    if number % 20 == 0 or number == len(jobs):
                        print(json.dumps({"scored_inputs": number, "total": len(jobs)}), flush=True)
    finally:
        for client in clients.values():
            client.close()
    candidates, outcomes = [], {}
    for mode in modes:
        for pool in POOLS:
            for blend in BLENDS:
                name = f"{mode}_{pool}_blend{int(blend * 100)}"
                rows = []
                for feature in features:
                    query = feature["query"]
                    receipt = scored[(query["id"], mode)]
                    docs = [Document.from_dict(doc) for doc in feature["pools"][pool]]
                    error = receipt.get("error") if pool not in receipt["pools"] else None
                    ranked = (blend_ranks(docs, receipt["pools"][pool], blend) if not error else [])
                    rows.append({**result_row(query, [doc.meta["page_id"] for doc in ranked]), "error": error})
                outcomes[name] = rows
                candidates.append({"name": name, "representation": mode, "pool": pool, "blend": blend,
                                   "metrics": summarize(rows), "errors": sum(bool(row["error"]) for row in rows)})
                write_jsonl(output / "rankings" / f"{name}.jsonl", rows)
    candidates.sort(key=lambda row: quality_key(row["metrics"]))
    write_json(output / "leaderboard.json", candidates)
    baseline = outcomes["legacy2200_control48_blend30"]
    write_json(output / "comparisons.json", {
        row["name"]: paired_company_bootstrap(baseline, outcomes[row["name"]]) for row in candidates[:10]})
    write_json(output / "summary.json", {
        "questions": len(queries), "scored_inputs": len(scored),
        "errors": sum("error" in row for row in scored.values()), "best_train": candidates[:5],
        "baseline": next(row for row in candidates if row["name"] == "legacy2200_control48_blend30"),
    })
    print(json.dumps([{"name": row["name"], "recall8": row["metrics"]["recall@8"],
                       "macro_recall8": row["metrics"]["macro_recall@8"]} for row in candidates[:8]]), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument("--aliases", required=True)
    parser.add_argument("--per-company", type=int, default=4)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--arms", default="legacy2200,head2200,head3000,windows2200")
    run(parser.parse_args())
