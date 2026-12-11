"""Page-addressed numeric QA through retrieval, source completion and verified arithmetic."""

import argparse
import json
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from decimal import Decimal

from haystack.components.generators.chat import OpenAIChatGenerator
from haystack.dataclasses import ChatMessage
from haystack.utils import Secret

from ragrag.archive import ArchiveRetriever
from ragrag.artifacts import fingerprint, read_jsonl, write_json, write_jsonl
from ragrag.embedding import record_usage
from ragrag.evidence import assemble_evidence
from ragrag.generation import run_chat_budgeted
from ragrag.numeric_evidence import EvidenceCalculationError, calculate_from_evidence
from ragrag.numeric_qa import SELECT_PROMPT
from ragrag.settings import ROOT, chat_kwargs, provider_settings
from ragrag.table_context import annotate_table_context


def run(args):
    output = ROOT / args.output
    output.mkdir(parents=True, exist_ok=False)
    cases = read_jsonl(ROOT / args.cases / "cases.jsonl")
    codes = {case["stock_code"] for case in cases}
    raw = {page["page_id"]: page for page in read_jsonl(ROOT / "data/prepared/cfqa-v4/pages.jsonl")
           if page["stock_code"] in codes}
    annotated = {page["page_id"]: page for page in annotate_table_context(list(raw.values()))[0]}
    settings = provider_settings()
    arms = ("ranked", "ranked_sources", "addressed_sources")
    write_json(output / "commitment.json", {
        "cases_source": args.cases, "case_hash": fingerprint(cases), "cases": len(cases),
        "arms": arms, "prompt": SELECT_PROMPT, "model": settings["LLM_MODEL"],
        "include_intermediate": args.continuation_pages,
        "boundary": "Template questions from real source tables explicitly name a physical PDF page. "
                    "This measures a page-addressed enterprise workflow, not natural unassisted search accuracy. "
                    "References and expected cells never enter requests. All arms use the same cell selector "
                    "and calculator. Source completion derives only from retrieved pages and document structure.",
    })
    logging.getLogger("haystack.components.preprocessors.recursive_splitter").setLevel(logging.ERROR)
    ranked = ArchiveRetriever(aliases_path=ROOT / args.aliases, edge_policy="facts")
    addressed = ArchiveRetriever(aliases_path=ROOT / args.aliases, edge_policy="facts", honor_pdf_page=True,
                                 candidate={"rerank": False})
    contexts, jobs = [], []
    try:
        for number, case in enumerate(cases, 1):
            first = ranked.search(case["question"])[:8]
            complete, receipt = assemble_evidence(first, raw, annotated, include_intermediate=args.continuation_pages)
            direct = addressed.search(case["question"])
            direct_complete, direct_receipt = assemble_evidence(
                direct, raw, annotated, top_k=len(direct), include_intermediate=args.continuation_pages)
            for arm, docs, assembly in (
                ("ranked", first, None), ("ranked_sources", complete, receipt),
                ("addressed_sources", direct_complete, direct_receipt),
            ):
                source_ids = list(dict.fromkeys(doc.meta["page_id"] for doc in docs))
                evidence = [{"page_id": pid, "rows": [
                    {"row": index, "type": row["type"], "text": row["text"]}
                    for index, row in enumerate(raw[pid]["rows"]) if row["type"] not in {"页眉", "页脚"}
                ]} for pid in source_ids]
                context = {"id": case["id"], "arm": arm, "source_page_ids": source_ids, "evidence": evidence,
                           "source_assembly": assembly, "question": case["question"],
                           "target_page_retrieved": case["page_id"] in source_ids,
                           "required_sources_provided": set(case["source_page_ids"]) <= set(source_ids)}
                contexts.append(context)
                jobs.append((case, context))
            if number % 40 == 0:
                print(json.dumps({"retrieved_cases": number, "total": len(cases)}), flush=True)
    finally:
        ranked.close()
        addressed.close()
    write_jsonl(output / "contexts.jsonl", contexts)
    jobs.sort(key=lambda pair: fingerprint([pair[0]["id"], pair[1]["arm"]]))

    def evaluate(job):
        case, context = job
        request = {key: context[key] for key in ("question", "evidence")}
        result = {key: context[key] for key in (
            "id", "arm", "source_page_ids", "target_page_retrieved", "required_sources_provided")}
        result.update(stock_code=case["stock_code"], operation=case["operation"], request_hash=fingerprint(request),
                      verified_correct=False, numeric_correct=False)
        generator = OpenAIChatGenerator(
            model=settings["LLM_MODEL"], api_base_url=settings["LLM_BASE_URL"],
            api_key=Secret.from_token(settings["LLM_API_KEY"]), timeout=120, max_retries=2,
            generation_kwargs=chat_kwargs(settings["LLM_MODEL"], 4096, json_mode=True))
        try:
            response, attempts = run_chat_budgeted(
                generator, [ChatMessage.from_system(SELECT_PROMPT),
                            ChatMessage.from_user(json.dumps(request, ensure_ascii=False))],
                model=settings["LLM_MODEL"], max_tokens=4096, usage_kind="numeric_retrieval_select")
            reply = response["replies"][0]
            usage = reply.meta.get("usage", {})
            record_usage({"kind": "numeric_retrieval_select", "model": settings["LLM_MODEL"],
                          "usage": usage, "status": "success"})
            plan = json.loads(reply.text)
            result.update(model_output=plan, usage=usage, attempts=attempts)
            try:
                answer = calculate_from_evidence(plan, raw, annotated, context["source_page_ids"])
            except (EvidenceCalculationError, KeyError, TypeError) as error:
                answer = {"abstain": True, "evidence_error": str(error)}
            result["answer"] = answer
            exact_selection = plan.get("cells") == case["expected_cells"]
            numeric = (not answer.get("abstain") and answer.get("unit") == case["expected_unit"]
                       and Decimal(str(answer["value"])) == Decimal(case["expected_value"]))
            citations = answer.get("citations", [])
            result.update(numeric_correct=numeric, exact_cells=exact_selection,
                          verified_correct=bool(numeric and exact_selection and case["page_id"] in citations
                                                and context["required_sources_provided"]))
        except Exception as error:
            result["error"] = type(error).__name__
        finally:
            generator.close()
        return result

    results = []
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        with (output / "answers.jsonl").open("w", encoding="utf-8") as stream:
            for number, future in enumerate(as_completed([executor.submit(evaluate, job) for job in jobs]), 1):
                result = future.result()
                results.append(result)
                stream.write(json.dumps(result, ensure_ascii=False) + "\n")
                stream.flush()
                if number % 25 == 0 or number == len(jobs):
                    print(json.dumps({"generated": number, "total": len(jobs)}), flush=True)
    summary = {}
    for arm in arms:
        rows = [row for row in results if row["arm"] == arm]
        summary[arm] = {
            "cases": len(rows), "errors": sum("error" in row for row in rows),
            **{key: sum(row.get(key, False) for row in rows) for key in (
                "target_page_retrieved", "required_sources_provided", "numeric_correct", "verified_correct")},
        }
    write_json(output / "summary.json", summary)
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--aliases", required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--continuation-pages", action="store_true")
    run(parser.parse_args())
