"""Train-only table-window search across old hybrid and new lexical retrieval."""

import argparse
import itertools
import json

from haystack import Document

from ragrag.artifacts import fingerprint, read_jsonl, write_json, write_jsonl
from ragrag.metrics import retrieval_metrics
from ragrag.optimization import quality_key, summarize
from ragrag.settings import ROOT
from ragrag.structure import annotate_pages, parent_page_map
from ragrag.table_context import annotate_table_context
from ragrag.table_window import build_continuation_links, windowed_pages


def run(args):
    output = ROOT / args.output
    output.mkdir(parents=True, exist_ok=False)
    sources = {
        "hybrid_v3": ("cfqa-v3", "runs/longrun-20261021/hybrid-cleaning-v1/legacy/train.jsonl"),
        "lexical_v4": ("cfqa-v4", "runs/longrun-20261021/lexical-rerank-train-v1/strict_original_blend30/train.jsonl"),
    }
    banks, links, parents = {}, {}, {}
    for family, (dataset, path) in sources.items():
        banks[family] = read_jsonl(ROOT / path)
        pages = read_jsonl(ROOT / f"data/prepared/{dataset}/pages.jsonl")
        links[family] = build_continuation_links(annotate_table_context(pages)[0])
        parents[family] = parent_page_map(annotate_pages(pages))
    proposals = [{"protected": 8, "anchors": 1, "max_neighbors": 0, "distance": 1, "direction": "next"}]
    for protected, anchors, count, distance, direction in itertools.product(
            [4, 5, 6, 7], [1, 2, 3], [1, 2, 3, 4], [1, 2], ["next", "both"]):
        if count <= 8 - protected:
            proposals.append({"protected": protected, "anchors": anchors, "max_neighbors": count,
                              "distance": distance, "direction": direction})
    write_json(output / "commitment.json", {
        "source_hashes": {family: fingerprint(rows) for family, rows in banks.items()},
        "proposals": proposals, "selection": "Combined company-macro Recall@8, then NDCG@10, "
        "with neither retrieval family's Recall@8 below its control.",
        "boundary": "Training only. Continuation links are derived solely from raw report structure. "
                    "The top-eight context budget is fixed; no API requests.",
    })
    trials = []
    for index, proposal in enumerate(proposals):
        combined, family_metrics = [], {}
        for family, rows in banks.items():
            results = []
            for row in rows:
                ranked, _ = windowed_pages(row["retrieved_pages"], links[family], **proposal)
                results.append({"id": row["id"], "stock_code": row["stock_code"],
                                "metrics": retrieval_metrics(ranked, row["gold_pages"])})
            combined.extend(results)
            family_metrics[family] = summarize(results)
        trials.append({"index": index, "policy": proposal, "metrics": summarize(combined),
                       "families": family_metrics})
    baseline = trials[0]
    valid = [trial for trial in trials if all(
        trial["families"][family]["recall@8"] >= baseline["families"][family]["recall@8"]
        for family in banks)]
    chosen = min(valid, key=lambda trial: quality_key(trial["metrics"]))
    write_jsonl(output / "trials.jsonl", trials)
    companies = sorted(baseline["metrics"]["per_company"], key=lambda code: fingerprint(["window-fold", code]))
    folds = []
    for fold in range(5):
        held_out = set(companies[fold::5])
        train_codes = set(companies) - held_out

        def fold_key(trial):
            return tuple(-sum(trial["metrics"]["per_company"][code][metric] for code in train_codes)
                         / len(train_codes) for metric in ("recall@8", "ndcg@10", "mrr"))

        winner = min(trials, key=fold_key)
        folds.append({"fold": fold, "held_out_companies": sorted(held_out), "selected_policy": winner["policy"],
                      "held_out_macro_recall_delta": sum(
                          winner["metrics"]["per_company"][code]["recall@8"]
                          - baseline["metrics"]["per_company"][code]["recall@8"]
                          for code in held_out) / len(held_out)})
    write_json(output / "selection.json", {"selected": chosen, "control": baseline, "company_folds": folds})
    for family, rows in banks.items():
        results = []
        for row in rows:
            ranked, additions = windowed_pages(row["retrieved_pages"], links[family], **chosen["policy"])
            originals = {doc.meta["page_id"]: doc for doc in map(Document.from_dict, row["documents"])}
            docs = [originals[page_id] if page_id in originals else parents[family][page_id] for page_id in ranked]
            results.append({**row, "retrieved_pages": ranked, "table_neighbors": additions,
                            "metrics": retrieval_metrics(ranked, row["gold_pages"]),
                            "documents": [doc.to_dict() for doc in docs]})
        write_jsonl(output / family / "train.jsonl", results)
    print(json.dumps({"trials": len(trials), "selected": chosen["policy"],
                      "control_macro_recall@8": baseline["metrics"]["macro_recall@8"],
                      "selected_macro_recall@8": chosen["metrics"]["macro_recall@8"],
                      "family_recall@8": {family: {
                          "before": baseline["families"][family]["recall@8"],
                          "after": chosen["families"][family]["recall@8"]} for family in banks},
                      "cross_validation_fold_deltas": [fold["held_out_macro_recall_delta"] for fold in folds]}),
          flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="runs/longrun-20261021/table-window-sweep-v1")
    run(parser.parse_args())
