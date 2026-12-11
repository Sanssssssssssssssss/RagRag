"""Score frozen candidate pools once, then sweep rank blends without extra API calls."""

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

from haystack import Document

from ragrag.artifacts import fingerprint, read_jsonl, write_json, write_jsonl
from ragrag.optimization import quality_key, result_row, summarize
from ragrag.reranking import CachedReranker, blend_ranks
from ragrag.settings import ROOT


def run(args):
    source = ROOT / args.source
    output = ROOT / args.output
    output.mkdir(parents=True, exist_ok=False)
    selection = json.loads((source / "selection.json").read_text(encoding="utf-8"))
    selected = selection["selected"]
    queries = {q["id"]: q for q in read_jsonl(ROOT / "data/prepared/cfqa-v4/train.jsonl")}
    prepared = {}
    for trial in selected:
        name = trial["candidate"]["name"]
        prepared[name] = read_jsonl(source / name / "train.jsonl")
        if {row["id"] for row in prepared[name]} != queries.keys():
            raise ValueError("Selected candidate has incomplete questions")
    reranker = CachedReranker(workers=args.workers)
    blends = [0., .3, .5, .7, .9, 1.]
    write_json(output / "commitment.json", {
        "selection_hash": fingerprint(selection), "source_hashes": {name: fingerprint(rows) for name, rows in prepared.items()},
        "reranker_model": reranker.model, "blends": blends,
        "boundary": "Train-only blend selection over fixed 48-page pools; errors count as zero retrieval quality. "
                    "No embedding or held-out question requests.",
    })
    scores = {name: [] for name in prepared}

    def score(name, row):
        started = time.perf_counter()
        documents = [Document.from_dict(doc) for doc in row["documents"]]
        try:
            values = reranker.scores(row["question"], documents)
            return {"id": row["id"], "candidate": name, "scores": values,
                    "document_ids": [doc.id for doc in documents],
                    "seconds": time.perf_counter() - started}
        except Exception as error:
            return {"id": row["id"], "candidate": name, "error": type(error).__name__,
                    "document_ids": [doc.id for doc in documents],
                    "seconds": time.perf_counter() - started}

    jobs = [(name, row) for name, rows in prepared.items() for row in rows]
    jobs.sort(key=lambda item: fingerprint(["rerank-order", item[0], item[1]["id"]]))
    try:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(score, name, row) for name, row in jobs]
            for number, future in enumerate(as_completed(futures), 1):
                receipt = future.result()
                scores[receipt["candidate"]].append(receipt)
                write_jsonl(output / receipt["candidate"] / "scores.jsonl",
                            sorted(scores[receipt["candidate"]], key=lambda row: row["id"]))
                if number % 25 == 0 or number == len(jobs):
                    print(json.dumps({"scored_pools": number, "total": len(jobs)}), flush=True)
    finally:
        reranker.close()
    def rank_rows(rows, receipts, blend):
        results = []
        for row in rows:
            score_receipt = receipts[row["id"]]
            docs = [Document.from_dict(doc) for doc in row["documents"]]
            failed = bool(score_receipt.get("error")) and blend != 1
            ranked = [] if failed else blend_ranks(
                docs, score_receipt.get("scores", [0.] * len(docs)), blend)
            result = result_row(queries[row["id"]], [doc.meta["page_id"] for doc in ranked])
            result.update(question=row["question"], gold_pages=queries[row["id"]]["gold_pages"],
                          documents=[doc.to_dict() for doc in ranked],
                          error=score_receipt.get("error") if failed else None)
            results.append(result)
        return results

    summaries, selected_blends = [], []
    for name, rows in prepared.items():
        receipts = {row["id"]: row for row in scores[name]}
        candidate_trials = []
        for blend in blends:
            results = rank_rows(rows, receipts, blend)
            label = f"{name}_blend{int(blend * 100)}"
            write_jsonl(output / label / "train-metrics.jsonl",
                        [{key: value for key, value in row.items() if key != "documents"} for row in results])
            original = next(trial["candidate"] for trial in selected if trial["candidate"]["name"] == name)
            candidate_trials.append({"candidate": {**original, "name": label, "blend": blend, "rerank": blend != 1},
                                     "metrics": summarize(results),
                                     "errors": sum(bool(row["error"]) for row in results)})
        candidate_trials.sort(key=lambda trial: quality_key(trial["metrics"]))
        summaries.extend(candidate_trials)
        selected_blends.append(candidate_trials[0])
        chosen = candidate_trials[0]["candidate"]
        write_jsonl(output / chosen["name"] / "train.jsonl", rank_rows(rows, receipts, chosen["blend"]))
    write_json(output / "summary.json", summaries)
    write_json(output / "selection.json", {"selected": selected_blends})
    print(json.dumps({"selected": [
        {"candidate": trial["candidate"], "macro_recall@8": trial["metrics"]["macro_recall@8"],
         "recall@8": trial["metrics"]["recall@8"], "errors": trial["errors"]}
        for trial in selected_blends]}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default="runs/longrun-20261021/lexical-sweep-v1")
    parser.add_argument("--output", default="runs/longrun-20261021/lexical-rerank-train-v1")
    parser.add_argument("--workers", type=int, default=4)
    run(parser.parse_args())
