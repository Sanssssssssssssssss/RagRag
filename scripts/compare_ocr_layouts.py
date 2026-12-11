"""Repeated numeric workflows that separate OCR resolution from layout representation."""

import argparse
import json
import logging
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from decimal import Decimal, InvalidOperation

from benchmark_ocr_qa import PROMPT
from haystack.components.generators.chat import OpenAIChatGenerator
from haystack.dataclasses import ChatMessage
from haystack.utils import Secret

from ragrag.archive import ArchiveRetriever
from ragrag.artifacts import fingerprint, write_json, write_jsonl
from ragrag.embedding import record_usage
from ragrag.generation import run_chat_budgeted
from ragrag.settings import ROOT, chat_kwargs, provider_settings


def check_answer(answer, case, evidence):
    citations = answer.get("citations", [])
    supplied = {item["page_id"]: item["text"] for item in evidence}
    valid_citations = (isinstance(citations, list) and all(isinstance(item, str) for item in citations)
                       and set(citations) <= set(supplied))
    if case.get("abstain"):
        exact = answer.get("abstain") is True and answer.get("value") in {"", None}
    else:
        try:
            exact = (answer.get("abstain") is False and answer.get("unit") == "元"
                     and answer.get("currency") == "CNY" and bool(citations)
                     and Decimal(str(answer.get("value"))) == Decimal(case["value"]))
        except (InvalidOperation, ValueError):
            exact = False
    text = "\n".join(supplied.get(pid, "") for pid in citations) if valid_citations else ""
    present = {value: bool(re.search(r"(?<![\d,.\-−])" + re.escape(value) + r"(?![\d,.])", text))
               for value in case.get("raw_values", [])}
    return {
        "exact_output_check": bool(exact and valid_citations), "citation_ids_valid": valid_citations,
        "reference_tokens_in_cited_text": present,
        "all_reference_tokens_present": all(present.values()) if present else None,
    }


def run(args):
    output = ROOT / args.output
    output.mkdir(parents=True, exist_ok=False)
    cases = json.loads((ROOT / args.cases).read_text(encoding="utf-8"))
    manifests = dict(item.split("=", 1) for item in args.manifests)
    settings = provider_settings()
    logging.getLogger("haystack.components.preprocessors.recursive_splitter").setLevel(logging.ERROR)
    write_json(output / "commitment.json", {
        "cases": cases, "case_hash": fingerprint(cases), "manifests": {
            name: json.loads((ROOT / path).read_text(encoding="utf-8")) for name, path in manifests.items()
        }, "prompt": PROMPT, "model": settings["LLM_MODEL"], "repetitions": args.repetitions,
        "boundary": "Agent visually checked selected PDF cells; not independent human labels. Explicit variants "
                    "compare source extraction and representation. Retrieval repeats are held fixed. "
                    "Exact numeric answer and source-token presence are separate checks. Token presence "
                    "does not establish row/column alignment. Original benchmark and labels are preserved.",
    })
    jobs, contexts = [], []
    for variant, path in manifests.items():
        runtime = ArchiveRetriever(aliases_path=ROOT / args.aliases, recovered_manifests=[ROOT / path])
        report_id = json.loads((ROOT / path).read_text(encoding="utf-8"))["report_id"]
        try:
            for case in cases:
                retrieved = runtime.search(case["question"])[:8]
                pid = f"{report_id}:{case['page']}"
                parent = runtime.loaded[report_id].system.parents[pid]
                for arm, docs in (("retrieved", retrieved), ("oracle", [parent])):
                    evidence = [{"page_id": doc.meta["page_id"], "text": doc.content[:10000]} for doc in docs]
                    context = {
                        "id": case["id"], "variant": variant, "arm": arm,
                        "question": case["question"], "evidence": evidence,
                        "labelled_page_retrieved": pid in {doc.meta["page_id"] for doc in docs},
                        "truncated_pages": [doc.meta["page_id"] for doc in docs if len(doc.content) > 10000],
                    }
                    contexts.append(context)
                    jobs.extend((case, context, repeat) for repeat in range(args.repetitions))
        finally:
            runtime.close()
    write_jsonl(output / "contexts.jsonl", contexts)
    jobs.sort(key=lambda item: fingerprint([item[1]["variant"], item[0]["id"], item[1]["arm"], item[2]]))

    def generate(job):
        case, context, repeat = job
        request = {key: context[key] for key in ("question", "evidence")}
        receipt = {key: context[key] for key in ("id", "variant", "arm", "labelled_page_retrieved")}
        receipt.update(repeat=repeat, input_hash=fingerprint(request))
        generator = OpenAIChatGenerator(
            model=settings["LLM_MODEL"], api_base_url=settings["LLM_BASE_URL"],
            api_key=Secret.from_token(settings["LLM_API_KEY"]), timeout=120, max_retries=2,
            generation_kwargs=chat_kwargs(settings["LLM_MODEL"], 4096, json_mode=True))
        try:
            response, attempts = run_chat_budgeted(
                generator, [ChatMessage.from_system(PROMPT),
                            ChatMessage.from_user(json.dumps(request, ensure_ascii=False))],
                model=settings["LLM_MODEL"], max_tokens=4096, usage_kind="ocr_layout_qa")
            reply = response["replies"][0]
            usage = reply.meta.get("usage", {})
            record_usage({"kind": "ocr_layout_qa", "model": settings["LLM_MODEL"],
                          "usage": usage, "status": "success"})
            answer = json.loads(reply.text)
            receipt.update(answer=answer, usage=usage, attempts=attempts,
                           **check_answer(answer, case, context["evidence"]))
        except Exception as error:
            receipt.update(error=type(error).__name__, exact_output_check=False)
        finally:
            generator.close()
        return receipt

    results = []
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        with (output / "answers.jsonl").open("w", encoding="utf-8") as stream:
            for number, future in enumerate(as_completed([executor.submit(generate, job) for job in jobs]), 1):
                result = future.result()
                results.append(result)
                stream.write(json.dumps(result, ensure_ascii=False) + "\n")
                stream.flush()
                if number % 20 == 0 or number == len(jobs):
                    print(json.dumps({"generated": number, "total": len(jobs)}), flush=True)
    summary = {}
    for variant in manifests:
        for arm in ("retrieved", "oracle"):
            rows = [row for row in results if row["variant"] == variant and row["arm"] == arm]
            summary[f"{variant}/{arm}"] = {
                "responses": len(rows), "errors": sum("error" in row for row in rows),
                "exact_output_check": sum(row["exact_output_check"] for row in rows),
                "correct_but_reference_tokens_absent": sum(
                    row["exact_output_check"] and row.get("all_reference_tokens_present") is False for row in rows),
                "all_repetitions_correct_cases": sum(
                    all(row["exact_output_check"] for row in rows if row["id"] == case["id"]) for case in cases),
            }
    write_json(output / "summary.json", summary)
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument("--aliases", required=True)
    parser.add_argument("--cases", default="configs/ocr_numeric_scenarios_v2.json")
    parser.add_argument("--manifests", nargs="+", required=True, help="variant=manifest.json")
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--workers", type=int, default=3)
    run(parser.parse_args())
