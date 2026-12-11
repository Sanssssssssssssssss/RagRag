"""End-to-end source extraction comparison on a fixed training-company subset."""

import argparse
import hashlib
import json
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed

from haystack import Document

from ragrag.archive import ArchiveRetriever
from ragrag.artifacts import fingerprint, read_jsonl, write_json, write_jsonl
from ragrag.generation import AnswerGenerator
from ragrag.optimization import paired_company_bootstrap, result_row, summarize
from ragrag.settings import ROOT, provider_settings


def run(args):
    output, native = ROOT / args.output, ROOT / args.native
    output.mkdir(parents=True, exist_ok=False)
    manifest_paths = sorted(native.glob("*/manifest.json"))
    manifests = [json.loads(path.read_text(encoding="utf-8")) for path in manifest_paths]
    report_ids = {manifest["report_id"] for manifest in manifests}
    selection = json.loads((ROOT / args.selection).read_text(encoding="utf-8"))
    if report_ids != {row["report_id"] for row in selection["reports"]}:
        raise ValueError("Prepared native sources differ from the selected training reports")
    original_hashes = {row["report_id"]: row["sha256"] for row in selection["reports"]}
    if any(row["split"] != args.split for row in selection["reports"]):
        raise ValueError("Selected source reports belong to a different company split")
    queries = [query for query in read_jsonl(ROOT / f"data/prepared/cfqa-v4/{args.split}.jsonl")
               if {pid.split(":")[0] for pid in query["gold_pages"]} <= report_ids]
    plain_paths = []
    for path, manifest in zip(manifest_paths, manifests, strict=True):
        pages_path = (path.parent / manifest["pages_file"]).resolve()
        if not pages_path.is_relative_to(path.parent.resolve()):
            raise ValueError("Prepared pages escaped their source directory")
        if hashlib.sha256(pages_path.read_bytes()).hexdigest() != manifest["pages_sha256"]:
            raise ValueError("Native source changed")
        pages = read_jsonl(pages_path)
        for page in pages:
            page["extraction"]["layout"] = "plain"
        directory = output / "plain-sources" / manifest["report_id"]
        write_jsonl(directory / "pages.jsonl", pages)
        converted = {**manifest, "layout": "plain", "pages_file": "pages.jsonl",
                     "pages_sha256": hashlib.sha256((directory / "pages.jsonl").read_bytes()).hexdigest(),
                     "parent_manifest": str(path.relative_to(ROOT))}
        write_json(directory / "manifest.json", converted)
        plain_paths.append(directory / "manifest.json")
    variants = {"original": []}
    for layout in args.layouts:
        variants[f"{args.variant_prefix}_{layout}"] = plain_paths if layout == "plain" else manifest_paths
    write_json(output / "commitment.json", {
        "queries": len(queries), "queries_hash": fingerprint(queries), "arms": list(variants), "split": args.split,
        "selection": selection, "native_sources": manifests, "model": provider_settings()["LLM_MODEL"],
        "boundary": "Natural questions from source-selected reports in the explicitly declared company split. "
        "Same scope, retrieval, reranker, prompt and output budget; source extraction/layout varies. "
        "Overlay source methods and retained/replaced page inventories are recorded in their manifests. "
        "Gold pages select the predeclared report subset and score retrieval; answers never receive labels.",
    })
    logging.getLogger("haystack.components.preprocessors.recursive_splitter").setLevel(logging.ERROR)

    def retrieve(item):
        arm, paths = item
        directory = output / arm
        directory.mkdir()
        runtime = ArchiveRetriever(aliases_path=ROOT / args.aliases, recovered_manifests=paths, edge_policy="facts")
        rows = []
        try:
            with (directory / "retrieval.jsonl").open("w", encoding="utf-8") as stream:
                for number, query in enumerate(queries, 1):
                    result = {key: query[key] for key in ("id", "stock_code", "question", "gold_pages")}
                    result.update(arm=arm, reference_answer=query["answer"])
                    try:
                        docs = runtime.search(query["question"])
                        if not docs:
                            raise ValueError("No report evidence retrieved")
                        trace = dict(runtime.last_trace)
                        if trace["source_sha256"] != original_hashes.get(trace["report_id"]):
                            raise ValueError("Retrieved source differs from the frozen selection")
                        result.update(result_row(query, [doc.meta["page_id"] for doc in docs]),
                                      documents=[doc.to_dict() for doc in docs[:8]], trace=trace)
                    except Exception as error:
                        result.update(result_row(query, []), error=type(error).__name__, documents=[])
                    rows.append(result)
                    stream.write(json.dumps(result, ensure_ascii=False) + "\n")
                    stream.flush()
                    if number % 40 == 0 or number == len(queries):
                        print(json.dumps({"arm": arm, "retrieved": number, "total": len(queries)}), flush=True)
        finally:
            runtime.close()
        return arm, rows

    rows_by_arm = {}
    with ThreadPoolExecutor(max_workers=3) as executor:
        for future in as_completed([executor.submit(retrieve, item) for item in variants.items()]):
            arm, rows = future.result()
            rows_by_arm[arm] = rows
    write_json(output / "retrieval-summary.json", {
        "arms": {arm: {**summarize(rows), "errors": sum("error" in row for row in rows)}
                 for arm, rows in rows_by_arm.items()},
        "paired_to_original": {arm: paired_company_bootstrap(rows_by_arm["original"], rows)
                               for arm, rows in rows_by_arm.items() if arm != "original"},
    })
    jobs = [row for rows in rows_by_arm.values() for row in rows]
    jobs.sort(key=lambda row: fingerprint([row["id"], row["arm"]]))

    def generate(row):
        result = {key: row[key] for key in ("id", "stock_code", "question", "reference_answer", "gold_pages", "arm")}
        if row.get("error"):
            return {**result, "error": row["error"]}
        generator = AnswerGenerator(4096)
        try:
            docs = [Document.from_dict(doc) for doc in row["documents"]]
            result.update(generator.answer(row["question"], docs, capture_evidence=True))
        except Exception as error:
            result["error"] = type(error).__name__
        finally:
            generator.close()
        return result

    answers = {arm: [] for arm in variants}
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        for number, future in enumerate(as_completed([executor.submit(generate, row) for row in jobs]), 1):
            result = future.result()
            answers[result["arm"]].append(result)
            with (output / result["arm"] / "answers.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(result, ensure_ascii=False) + "\n")
            if number % 25 == 0 or number == len(jobs):
                print(json.dumps({"generated": number, "total": len(jobs)}), flush=True)
    write_json(output / "generation-summary.json", {
        arm: {"responses": len(rows), "errors": sum("error" in row for row in rows),
              "abstentions": sum(bool(row.get("abstain")) for row in rows),
              "truncated_context_answers": sum(bool(row.get("truncated_context_pages")) for row in rows),
              "invalid_citation_answers": sum(bool(row.get("invalid_citations")) for row in rows)}
        for arm, rows in answers.items()
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--native", required=True)
    parser.add_argument("--selection", required=True)
    parser.add_argument("--aliases", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--split", choices=["train", "dev", "test"], default="train")
    parser.add_argument("--layouts", nargs="+", choices=["plain", "coordinates"], default=["plain", "coordinates"])
    parser.add_argument("--variant-prefix", default="native")
    run(parser.parse_args())
