"""Measure source visibility after repair without generating answers."""

import argparse
import json
import logging
import time
from pathlib import Path

from benchmark_source_scenarios import raw_token_present

from ragrag.archive import ArchiveRetriever
from ragrag.artifacts import fingerprint, write_json
from ragrag.recovered_sources import load_recovery_catalog
from ragrag.settings import ROOT


def run(args):
    output = ROOT / args.output
    output.mkdir(parents=True, exist_ok=False)
    cases = json.loads((ROOT / args.cases).read_text(encoding="utf-8"))
    if not cases or len({case["id"] for case in cases}) != len(cases):
        raise ValueError("Expected a nonempty set of distinct source cases")
    for case in cases:
        if not case["gold_pages"] or any(
            not isinstance(pid, str) or not pid.startswith(case["report_id"] + ":")
            or not pid.rsplit(":", 1)[1].isdigit() for pid in case["gold_pages"]
        ):
            raise ValueError("Reference pages must use the report_id:physical_page format")
    variants = {}
    for specification in args.variants:
        name, directory = specification.split("=", 1)
        if name in variants:
            raise ValueError("Duplicate source variant")
        manifests = []
        if directory != "-":
            path = ROOT / directory
            candidates = load_recovery_catalog(path) if path.is_file() else list(path.rglob("manifest.json"))
            for rid in sorted({case["report_id"] for case in cases}):
                matches = [p for p in candidates
                           if json.loads(p.read_text(encoding="utf-8")).get("report_id") == rid]
                if len(matches) != 1:
                    raise ValueError("Each report needs exactly one matching recovery manifest")
                manifests.extend(matches)
        variants[name] = manifests
    write_json(output / "commitment.json", {
        "case_hash": fingerprint(cases), "cases_file": args.cases,
        "variants": {name: [json.loads(p.read_text(encoding="utf-8")) for p in manifests]
                     for name, manifests in variants.items()},
        "rerank_modes": args.rerank_modes, "context_pages": args.context_pages,
        "runtime": str(Path(__file__).resolve().parents[1]),
        "boundary": "Questions alone enter retrieval; reference pages and fact strings are only scored afterward. "
                    "Literal visibility is not table alignment, semantic correctness or generated-answer accuracy. "
                    "Gold-page text is saved for source inspection and is never added to retrieval evidence.",
    })
    logging.getLogger("haystack.components.preprocessors.recursive_splitter").setLevel(logging.ERROR)
    rows = []
    with (output / "results.jsonl").open("w", encoding="utf-8") as stream:
        for variant, manifests in variants.items():
            for mode in args.rerank_modes:
                runtime = ArchiveRetriever(
                    aliases_path=ROOT / args.aliases, recovered_manifests=manifests,
                    edge_policy="facts", candidate={"rerank": mode == "reranked"})
                try:
                    for case in cases:
                        started = time.perf_counter()
                        row = {"id": case["id"], "variant": variant, "mode": mode,
                               "report_id": case["report_id"]}
                        try:
                            docs = runtime.search(case["question"])
                            trace = dict(runtime.last_trace)
                            if trace.get("report_id") != case["report_id"]:
                                raise ValueError("Question resolved to another report")
                            pages = runtime.report_pages(case["report_id"])
                            evidence = [{"page_id": doc.meta["page_id"], "text": doc.content,
                                         "score": doc.score} for doc in docs[:args.context_pages]]
                            text = "\n".join(item["text"] or "" for item in evidence)
                            gold = [{"page_id": pid, "rows": pages[pid]["rows"],
                                     "extraction": pages[pid].get("extraction")}
                                    for pid in case["gold_pages"]]
                            source_text = "\n".join(item["text"] for page in gold for item in page["rows"])
                            tokens = {value: raw_token_present(value, text) for value in case.get("raw_values", [])}
                            row.update(
                                trace=trace, retrieved_pages=[doc.meta["page_id"] for doc in docs],
                                evidence=evidence, gold_source_pages=gold,
                                gold_pages_in_context=set(case["gold_pages"]) <=
                                {item["page_id"] for item in evidence},
                                required_groups_visible=[any(term in text for term in group)
                                                         for group in case.get("required_groups", [])],
                                literal_tokens_in_context=tokens,
                                literal_tokens_in_gold_pages={
                                    value: raw_token_present(value, source_text)
                                    for value in case.get("raw_values", [])},
                            )
                        except Exception as error:
                            row.update(error=type(error).__name__)
                        row["seconds"] = time.perf_counter() - started
                        rows.append(row)
                        stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                        stream.flush()
                        print(json.dumps({key: value for key, value in row.items()
                                          if key in {"id", "variant", "mode", "error", "gold_pages_in_context"}}),
                              flush=True)
                finally:
                    runtime.close()
    summary = {}
    for variant in variants:
        for mode in args.rerank_modes:
            selected = [row for row in rows if row["variant"] == variant and row["mode"] == mode]
            summary[f"{variant}/{mode}"] = {
                "queries": len(selected), "errors": sum("error" in row for row in selected),
                "all_gold_pages_in_context": sum(row.get("gold_pages_in_context", False) for row in selected),
                "all_required_groups_visible": sum(
                    "error" not in row and all(row["required_groups_visible"]) for row in selected),
                "all_literal_reference_tokens_visible": sum(
                    "error" not in row and bool(row["literal_tokens_in_context"])
                    and all(row["literal_tokens_in_context"].values()) for row in selected),
            }
    write_json(output / "summary.json", summary)
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", required=True)
    parser.add_argument("--variants", nargs="+", required=True)
    parser.add_argument("--aliases", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--context-pages", type=int, default=8)
    parser.add_argument("--rerank-modes", nargs="+", choices=["lexical", "reranked"],
                        default=["lexical", "reranked"])
    run(parser.parse_args())
