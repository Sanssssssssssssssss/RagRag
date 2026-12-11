"""Leave-one-company-out fit of two query-class blend weights using stored scores."""

import argparse
import json
import re
from collections import Counter

from haystack import Document

from ragrag.artifacts import fingerprint, read_jsonl, write_json, write_jsonl
from ragrag.optimization import paired_company_bootstrap, result_row, summarize
from ragrag.reranking import blend_ranks
from ragrag.settings import ROOT

NARRATIVE = r"原因|为何|为什么|措施|风险|政策|经营范围|主营业务|优势|战略|制度|简历|履历|职位|任职|历任"
NUMERICAL = r"多少|几[个名人岁]|金额|比例|占比|增长|增减|差额|合计|万元|亿元|净利润|净额|费用|收入|成本|产量|销量|每股|余额|总额"
BLENDS = [step / 20 for step in range(21)]


def query_class(question):
    return ("numerical" if not re.search(NARRATIVE, question) and re.search(NUMERICAL, question)
            else "narrative")


def prepare(path):
    rows = read_jsonl(path)
    if len({row["id"] for row in rows}) != len(rows):
        raise ValueError("Duplicate question IDs in frozen scores")
    features, replay = {}, {}
    for row in rows:
        if row.get("error"):
            raise ValueError("Stored reranking has an execution error")
        docs = sorted([Document.from_dict(doc) for doc in row["documents"]],
                      key=lambda doc: doc.meta["candidate_rank"])
        if [doc.meta["candidate_rank"] for doc in docs] != list(range(1, len(docs) + 1)):
            raise ValueError("Original candidate ranks are incomplete")
        scores = [doc.meta["rerank_score"] for doc in docs]
        features[row["id"]] = query_class(row["question"])
        for blend in BLENDS:
            ranked = blend_ranks(docs, scores, blend)
            result = {**result_row(row, [doc.meta["page_id"] for doc in ranked]),
                      "query_class": features[row["id"]], "blend": blend}
            replay[(row["id"], blend)] = result
        if replay[(row["id"], .3)]["retrieved_pages"] != row["retrieved_pages"]:
            raise ValueError("Stored blend30 ranking could not be exactly reproduced")
    return rows, features, replay


def fit(rows, features, replay):
    counts = Counter(row["stock_code"] for row in rows)
    chosen, diagnostics = {}, {}
    for bucket in ("numerical", "narrative"):
        subset = [row for row in rows if features[row["id"]] == bucket]
        if not subset:
            chosen[bucket], diagnostics[bucket] = .3, []
            continue
        grid = []
        for blend in BLENDS:
            weights = sum(1 / counts[row["stock_code"]] for row in subset)
            grid.append({
                "blend": blend,
                **{metric: sum(replay[(row["id"], blend)]["metrics"][metric] /
                               counts[row["stock_code"]] for row in subset) / weights
                   for metric in ("recall@8", "ndcg@10")},
            })
        grid.sort(key=lambda row: (-row["recall@8"], -row["ndcg@10"], abs(row["blend"] - .3), row["blend"]))
        chosen[bucket], diagnostics[bucket] = grid[0]["blend"], grid
    return chosen, diagnostics


def run(args):
    output = ROOT / args.output
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "protocol.json", {
        "training": args.train, "development": args.dev, "narrative_pattern": NARRATIVE,
        "numerical_pattern": NUMERICAL, "blend_grid": BLENDS, "control_blend": .3,
        "selection": "Fit each query class using company-weighted Recall@8 then NDCG@10; "
                     "ties prefer the retained blend30. Check leave-one-company-out predictions. "
                     "Freeze full-training weights before reading development rows.",
        "boundary": "Offline retrieval replay, no answer generation or API calls. Query classes use only "
                    "question text. Development companies were used for earlier separate experiments; "
                    "this is not the untouched final test. No default changes follow automatically.",
    })
    train, features, replay = prepare(ROOT / args.train)
    companies = sorted({row["stock_code"] for row in train})
    folds, held_rows = [], []
    for company in companies:
        fitted, _ = fit([row for row in train if row["stock_code"] != company], features, replay)
        folds.append({"held_company": company, "weights": fitted})
        held_rows.extend(replay[(row["id"], fitted[features[row["id"]]])]
                         for row in train if row["stock_code"] == company)
    weights, grids = fit(train, features, replay)
    write_json(output / "frozen-selection.json", {
        "weights": weights, "training_hash": fingerprint(train), "folds": folds, "grids": grids,
        "class_counts": dict(Counter(features.values())),
    })
    control = [replay[(row["id"], .3)] for row in train]
    fitted = [replay[(row["id"], weights[features[row["id"]]])] for row in train]
    results = {
        "train_control": summarize(control), "train_fit": summarize(fitted),
        "leave_one_company_out": summarize(held_rows),
        "train_fit_delta": paired_company_bootstrap(control, fitted),
        "held_company_delta": paired_company_bootstrap(control, held_rows),
    }
    write_jsonl(output / "train-control.jsonl", control)
    write_jsonl(output / "train-fit.jsonl", fitted)
    write_jsonl(output / "held-companies.jsonl", held_rows)
    if args.dev:
        dev, dev_features, dev_replay = prepare(ROOT / args.dev)
        if set(companies) & {row["stock_code"] for row in dev}:
            raise ValueError("Training and development company splits overlap")
        dev_control = [dev_replay[(row["id"], .3)] for row in dev]
        dev_selected = [dev_replay[(row["id"], weights[dev_features[row["id"]]])] for row in dev]
        write_jsonl(output / "dev-control.jsonl", dev_control)
        write_jsonl(output / "dev-selected.jsonl", dev_selected)
        results.update(dev_control=summarize(dev_control), dev_selected=summarize(dev_selected),
                       dev_delta=paired_company_bootstrap(dev_control, dev_selected),
                       dev_hash=fingerprint(dev))
    write_json(output / "summary.json", results)
    print(json.dumps({"weights": weights, "held_company_delta": results["held_company_delta"],
                      "dev_delta": results.get("dev_delta")}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", required=True)
    parser.add_argument("--dev")
    parser.add_argument("--output", required=True)
    run(parser.parse_args())
