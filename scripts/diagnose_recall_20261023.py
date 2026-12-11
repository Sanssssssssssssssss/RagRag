"""Frozen offline development diagnosis; no production retrieval changes."""

import argparse
import hashlib
import json
import logging
import re
from collections import Counter
from dataclasses import replace

import offline_network

offline_network.block_network()

import bm25s  # noqa: E402
import numpy as np  # noqa: E402

from ragrag.advanced import fuse_candidates, strip_entities  # noqa: E402
from ragrag.archive import ArchiveRetriever, ReportArchive  # noqa: E402
from ragrag.artifacts import fingerprint, read_jsonl, write_json, write_jsonl  # noqa: E402
from ragrag.metrics import retrieval_metrics  # noqa: E402
from ragrag.retrieval import tokens  # noqa: E402
from ragrag.settings import ROOT  # noqa: E402
from ragrag.structure import page_rank_fusion  # noqa: E402


def bigrams(text):
    result = []
    for token in re.findall(r"[\u4e00-\u9fff]+|[A-Za-z0-9_]+", text.lower()):
        if re.fullmatch(r"[\u4e00-\u9fff]+", token):
            result.extend(token[i:i + 2] for i in range(len(token) - 1))
        else:
            result.append(token)
    return result


def rankings(documents):
    return list(dict.fromkeys(doc.meta["page_id"] for doc in documents))


def gold_ranks(documents, gold):
    pages = rankings(documents)
    return {page: pages.index(page) + 1 if page in pages else None for page in gold}


def preview(documents, gold):
    selected = list(documents[:10])
    selected.extend(doc for doc in documents[10:] if doc.meta["page_id"] in gold)
    return [{"rank": index + 1, "page_id": doc.meta["page_id"], "score": doc.score,
             "text": doc.content[:1600]} for index, doc in enumerate(documents) if doc in selected]


def main(args):
    if args.coverage_screen:
        return coverage_screen(args)
    if args.source_audit:
        return audit_sources(args)
    out = ROOT / args.output
    out.mkdir(parents=True, exist_ok=False)
    ledger = ROOT / "runs/api-usage.jsonl"
    ledger_before = hashlib.sha256(ledger.read_bytes()).hexdigest()
    logging.getLogger("haystack.components.preprocessors.recursive_splitter").setLevel(logging.ERROR)
    queries = sorted(read_jsonl(ROOT / "data/prepared/cfqa-v4/dev.jsonl"),
                     key=lambda q: (q["stock_code"], q["year"], q["id"]))
    write_json(out / "commitment.json", {
        "cases": len(queries), "input_hash": fingerprint(queries), "split": "exposed_dev",
        "arms": ["baseline", "child_only", "table_only", "page_only", "rrf_10", "rrf_60",
                 "char_bigrams_only", "char_bigrams_20pct"],
        "change_policy": "Diagnostic adapters only; no production changes or automatic promotion.",
        "no_gold_routing": True, "network_disabled": True, "rerank": False,
        "arm_design": "Single branches diagnose fusion. k=10/60 bracket default30. Independent character "
        "bigram page index diagnoses segmentation; fixed 20 percent fourth-branch weight, no tuned lexicon.",
    })
    runtime = ArchiveRetriever(aliases_path=ROOT / args.aliases, candidate={"rerank": False}, edge_policy="facts")
    rows, diagnostics, char_report, char_index, char_docs = [], [], "", None, None
    try:
        for position, query in enumerate(queries, 1):
            result = runtime.search(query["question"])
            trace = dict(runtime.last_trace)
            rid = trace["report_id"]
            loaded = runtime.loaded[rid]
            system = loaded.system
            effective = trace["effective_question"]
            lexical_query = strip_entities(effective, system.reports[rid])
            branches = system.recall_branches(effective, rid)
            if char_report != rid:
                char_docs = list(system.parents.values())
                char_index = bm25s.BM25(k1=1.2, b=.35)
                char_index.index([bigrams(doc.content) for doc in char_docs], show_progress=False)
                char_report = rid
            indices, scores = char_index.retrieve([bigrams(lexical_query)], k=min(80, len(char_docs)),
                                                  show_progress=False)
            char_result = [replace(char_docs[int(i)], score=float(score))
                           for i, score in zip(indices[0], scores[0], strict=True) if score > 0]
            arms = {"baseline": result}
            for name, branch in zip(("child_only", "table_only", "page_only"), branches[0], strict=True):
                arms[name] = page_rank_fusion([branch], system.parents, top_k=48, k=30)
            for k in (10, 60):
                arms[f"rrf_{k}"] = fuse_candidates(branches, system.parents, {**system.candidate, "rrf_k": k})
            arms["char_bigrams_only"] = char_result[:48]
            arms["char_bigrams_20pct"] = page_rank_fusion(
                branches[0] + [char_result], system.parents, weights=[.32, .28, .20, .20], k=30, top_k=48)
            gold = query["gold_pages"]
            base_metrics = retrieval_metrics(rankings(result), gold)
            row = {"id": query["id"], "question": query["question"], "gold_pages": gold,
                   "report_id": rid, "lexical_query": lexical_query, "tokens": list(tokens(lexical_query)),
                   "arms": {name: {"pages": rankings(docs), "gold_ranks": gold_ranks(docs, gold),
                                    "metrics": retrieval_metrics(rankings(docs), gold)}
                            for name, docs in arms.items()},
                   "branch_gold_ranks": {name: gold_ranks(docs, gold) for name, docs in
                                         zip(("child", "table", "page"), branches[0], strict=True)},
                   "source_sha256": trace["source_sha256"]}
            rows.append(row)
            if base_metrics["recall@8"] < 1:
                gold_documents = [system.parents[g] for g in gold if g in system.parents]
                diagnostics.append({**query, "lexical_query": lexical_query, "tokens": row["tokens"],
                    "gold_present_in_index": len(gold_documents) == len(gold),
                    "gold_documents": [{"page_id": doc.meta["page_id"], "text": doc.content,
                                        "shared_tokens": sorted(set(tokens(lexical_query)) & set(tokens(doc.content)))}
                                       for doc in gold_documents],
                    "retrieved": preview(result, gold),
                    "branches": {name: preview(docs, gold) for name, docs in
                                 zip(("child", "table", "page"), branches[0], strict=True)},
                    "original_gold_rows": [page for page in loaded.pages if page["page_id"] in gold]})
            if position % 40 == 0 or position == len(queries):
                print(json.dumps({"completed": position, "total": len(queries)}), flush=True)
    finally:
        runtime.close()
    summaries = {}
    for name in rows[0]["arms"]:
        values = [row["arms"][name]["metrics"] for row in rows]
        summaries[name] = {"cases": len(values), **{metric: float(np.mean([v[metric] for v in values]))
                                                   for metric in ("recall@8", "ndcg@10", "all_evidence@8")},
                           "improved": sum(row["arms"][name]["metrics"]["recall@8"] >
                                           row["arms"]["baseline"]["metrics"]["recall@8"] for row in rows),
                           "declined": sum(row["arms"][name]["metrics"]["recall@8"] <
                                           row["arms"]["baseline"]["metrics"]["recall@8"] for row in rows)}
    missing = [row for row in rows if row["arms"]["baseline"]["metrics"]["recall@8"] < 1]
    histogram = Counter()
    for row in missing:
        missed = set(row["gold_pages"]) - set(row["arms"]["baseline"]["pages"][:8])
        ranks = [row["branch_gold_ranks"][branch][page] for page in missed for branch in ("child", "table", "page")]
        histogram["missed_gold_in_branch_top8" if any(rank is not None and rank <= 8 for rank in ranks) else
                  "missed_gold_only_below_branch_top8" if any(rank is not None for rank in ranks) else
                  "missed_gold_absent_from_returned_branches"] += 1
    ledger_after = hashlib.sha256(ledger.read_bytes()).hexdigest()
    summary = {"arms": summaries, "incomplete_recall_cases": len(missing), "failure_buckets": dict(histogram),
               "gold_missing_from_index": sum(not row["gold_present_in_index"] for row in diagnostics),
               "network_attempts": offline_network.ATTEMPTS, "api_usage_unchanged": ledger_before == ledger_after,
               "api_usage_sha256": ledger_after,
               "boundary": "Paired exposed development diagnosis; no heldout claims; labels kept unchanged."}
    write_jsonl(out / "results.jsonl", rows)
    write_jsonl(out / "failures-with-source.jsonl", diagnostics)
    write_json(out / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    if offline_network.ATTEMPTS or ledger_before != ledger_after:
        raise AssertionError("Offline boundary failed")


def audit_sources(args):
    """Locate reference claims; gold labels and answer strings are never query inputs."""
    anchors = {
        "cfqa-8057": ["已投重点项目发展良好", "中钢新型项目"],
        "cfqa-6567": ["WLCSP", "USON"],
        "cfqa-8565": ["82642694.44"], "cfqa-8566": ["19599663.01"],
        "cfqa-8567": ["4636770.86"], "cfqa-8614": ["396093888.58"],
        "cfqa-2195": ["197533285.00"], "cfqa-2199": ["121756775.15"],
        "cfqa-2200": ["63651719.16"], "cfqa-6266": ["火控系统"],
        "cfqa-278": ["民生信托"], "cfqa-2788": ["芯片等重点领域持续研发投入"],
    }
    out = ROOT / args.output
    out.mkdir(parents=True, exist_ok=False)
    ledger = ROOT / "runs/api-usage.jsonl"
    before = hashlib.sha256(ledger.read_bytes()).hexdigest()
    runtime = ArchiveRetriever(aliases_path=ROOT / args.aliases, candidate={"rerank": False}, edge_policy="facts")
    rows = []
    try:
        for query in sorted(read_jsonl(ROOT / "data/prepared/cfqa-v4/dev.jsonl"), key=lambda q: q["id"]):
            if query["id"] not in anchors:
                continue
            result = runtime.search(query["question"])
            trace = dict(runtime.last_trace)
            loaded = runtime.loaded[trace["report_id"]]
            pages = rankings(result)
            matches = []
            for page in loaded.pages:
                matched_rows = []
                for row_index, row in enumerate(page["rows"]):
                    compact = re.sub(r"[\s,，]", "", row["text"]).lower()
                    found = [a for a in anchors[query["id"]] if a.lower() in compact]
                    if found:
                        matched_rows.append({"source_row": row_index, "type": row["type"],
                                             "text": row["text"], "anchors": found})
                if matched_rows:
                    matches.append({"page_id": page["page_id"], "rows": matched_rows,
                                    "baseline_rank": pages.index(page["page_id"]) + 1
                                    if page["page_id"] in pages else None})
            rows.append({**query, "anchors": anchors[query["id"]], "anchor_matches": matches,
                         "gold_raw_pages": [page for page in loaded.pages if page["page_id"] in query["gold_pages"]],
                         "top8": pages[:8], "source_sha256": trace["source_sha256"],
                         "boundary": "Reference-anchor search is manual diagnosis, not relevance judgment or automatic relabeling."})
    finally:
        runtime.close()
    after = hashlib.sha256(ledger.read_bytes()).hexdigest()
    write_jsonl(out / "source-audit.jsonl", rows)
    write_json(out / "summary.json", {"cases": len(rows), "network_attempts": offline_network.ATTEMPTS,
                                      "api_usage_unchanged": before == after, "api_usage_sha256": after,
                                      "labels_modified": False})
    print(json.dumps({"cases": len(rows), "network_attempts": offline_network.ATTEMPTS}), flush=True)
    if offline_network.ATTEMPTS or before != after:
        raise AssertionError("Offline boundary failed")


def coverage_screen(args):
    """Review candidates only: neither low overlap nor missing digits proves wrong labels."""
    out = ROOT / args.output
    out.mkdir(parents=True, exist_ok=False)
    ledger = ROOT / "runs/api-usage.jsonl"
    before = hashlib.sha256(ledger.read_bytes()).hexdigest()
    queries = sorted(read_jsonl(ROOT / "data/prepared/cfqa-v4/dev.jsonl"),
                     key=lambda q: (q["stock_code"], q["year"], q["id"]))
    audit_rows = read_jsonl(ROOT / "runs/offline-research-20261023/recall-source-v1/source-audit.jsonl")
    proof_pages = {page for row in audit_rows for page in row["gold_pages"]}
    proof_pages.update(match["page_id"] for row in audit_rows for match in row["anchor_matches"]
                       if row["id"] != "cfqa-278" or match["page_id"].endswith(":38"))
    archive = ReportArchive(aliases_path=ROOT / args.aliases)
    rows, sources, proofs, loaded_id, page_map = [], {}, [], None, {}
    try:
        for query in queries:
            rid = archive.resolve(query["question"])
            if rid != loaded_id:
                pages, audit = archive.read(rid)
                page_map = {page["page_id"]: page for page in pages}
                sources[rid] = {"sha256": audit["sha256"], "filename": archive.reports[rid]["filename"]}
                proofs.extend({**page, "page_coordinate": "FinGLM TXT raw page field; physical PDF unverified",
                               "source_sha256": audit["sha256"],
                               "extracted_page_markers": [row for row in page["rows"]
                                                          if row["type"] in {"页眉", "页脚"}]}
                              for page in pages if page["page_id"] in proof_pages)
                loaded_id = rid
            lexical_query = strip_entities(query["question"], archive.reports[rid])
            query_terms = set(tokens(lexical_query))
            screening_terms = {term for term in query_terms if len(term) >= 2 and term != "公司"}
            compact_answer = re.sub(r"[\s,，]", "", query["answer"])
            reference_numbers = sorted(set(re.findall(r"(?<!\d)\d{6,}(?:\.\d+)?", compact_answer)))
            gold_rows = []
            for identifier in query["gold_pages"]:
                page = page_map.get(identifier)
                text = "\n".join(row["text"] for row in page["rows"]
                                 if row["type"] not in {"页眉", "页脚"}) if page else ""
                compact_body = re.sub(r"[\s,，]", "", text)
                page_terms = set(tokens(text))
                shared = sorted(screening_terms & page_terms)
                coverage = len(shared) / len(screening_terms) if screening_terms else None
                number_hits = [number for number in reference_numbers if number in compact_body]
                reasons = []
                if not page:
                    reasons.append("source_page_missing")
                if coverage is not None and coverage <= .5:
                    reasons.append("at_most_half_query_terms_present")
                if reference_numbers and not number_hits:
                    reasons.append("no_reference_long_number_present")
                gold_rows.append({"page_id": identifier, "screening_tokens": sorted(screening_terms),
                                  "shared_tokens": shared, "token_coverage": coverage,
                                  "reference_numbers": reference_numbers, "number_hits": number_hits,
                                  "flags": reasons})
            rows.append({"id": query["id"], "question": query["question"], "gold": gold_rows,
                         "review_candidate": any(row["flags"] for row in gold_rows),
                         "semantic_verdict": None})
    finally:
        archive.close()
    after = hashlib.sha256(ledger.read_bytes()).hexdigest()
    summary = {"cases": len(rows), "gold_page_associations": sum(len(row["gold"]) for row in rows),
               "flagged_cases": sum(row["review_candidate"] for row in rows),
               "flagged_page_associations": sum(bool(page["flags"]) for row in rows for page in row["gold"]),
               "reports": len(sources), "network_attempts": offline_network.ATTEMPTS,
               "api_usage_unchanged": before == after, "api_usage_sha256": after,
               "policy": "Fixed screening: >=2-character query terms excluding company; coverage<=0.5 or "
               "no reference number of >=6 digits on a labeled page. Flags are review candidates, not errors. "
               "All labels unchanged; no PDF downloaded or physically verified."}
    write_jsonl(out / "coverage-screen.jsonl", rows)
    write_jsonl(out / "source-proof-pages.jsonl", proofs)
    write_json(out / "sources.json", sources)
    write_json(out / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    if offline_network.ATTEMPTS or before != after:
        raise AssertionError("Offline boundary failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument("--aliases", default="runs/longrun-20261021/archive-aliases-v6/aliases.json")
    parser.add_argument("--source-audit", action="store_true")
    parser.add_argument("--coverage-screen", action="store_true")
    main(parser.parse_args())
