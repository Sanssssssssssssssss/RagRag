"""Command-line entry points for repeatable RAG experiments."""

import argparse
import json
import logging
from pathlib import Path

from ragrag.artifacts import read_jsonl, write_json
from ragrag.cleaning import build_chunks
from ragrag.embedding import EmbeddingService
from ragrag.experiment import evaluate_holdout, sweep
from ragrag.generation import PROMPT_PROFILES, AnswerGenerator
from ragrag.prepare import prepare_dataset
from ragrag.retrieval import RetrievalSystem
from ragrag.settings import ROOT


def main():
    parser = argparse.ArgumentParser(description="Haystack Chinese annual-report RAG")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("prepare")
    run = sub.add_parser("sweep")
    run.add_argument("--name", required=True)
    run.add_argument("--config", type=Path, default=ROOT / "configs/experiment.json")
    holdout = sub.add_parser("holdout")
    holdout.add_argument("--name", required=True)
    holdout.add_argument("--answers", type=int, default=0)
    ask = sub.add_parser("ask")
    ask.add_argument("question")
    ask.add_argument("--run", required=True)
    ask.add_argument("--output", type=Path)
    agent = sub.add_parser("agent")
    agent.add_argument("question")
    agent.add_argument("--run", required=True)
    agent.add_argument("--output", type=Path)
    archive = sub.add_parser("archive-ask")
    archive.add_argument("question")
    archive.add_argument("--aliases", required=True, type=Path)
    archive.add_argument("--no-rerank", action="store_true")
    archive.add_argument("--confirm-report", default="", help="Explicitly select a returned company candidate")
    archive.add_argument("--conservative-edges", action="store_true")
    archive.add_argument("--capture-evidence", action="store_true")
    archive.add_argument("--recovered-manifest", action="append", type=Path, default=[])
    archive.add_argument("--recovered-catalog", type=Path, help="Explicit version-bound list of recovered sources")
    archive.add_argument("--reports", nargs="+", help="Explicit report IDs for a comparison, e.g. 601390-2021")
    archive.add_argument("--pages-per-report", type=int, default=4)
    archive.add_argument("--context-pages", type=int, choices=range(1, 25), default=8)
    archive.add_argument("--cache-reports", type=int, default=2)
    archive.add_argument("--no-source-context", action="store_true",
                         help="Use retrieved pages without auxiliary table-header excerpts")
    archive.add_argument("--prompt-profile", choices=list(PROMPT_PROFILES), default="baseline")
    archive.add_argument("--edge-policy", choices=["legacy", "facts", "conservative"])
    archive.add_argument("--honor-pdf-page", action="store_true", help="Read explicitly requested physical PDF pages")
    archive.add_argument("--output", type=Path)
    numeric = sub.add_parser("archive-calculate")
    numeric.add_argument("question")
    numeric.add_argument("--aliases", required=True, type=Path)
    numeric.add_argument("--confirm-report", default="")
    numeric.add_argument("--honor-pdf-page", action="store_true")
    numeric.add_argument("--recovered-manifest", action="append", type=Path, default=[])
    numeric.add_argument("--recovered-catalog", type=Path)
    numeric.add_argument("--selection-profile", choices=["baseline", "report-scope-v1"], default="baseline")
    numeric.add_argument("--verify-statement-scope", action="store_true")
    numeric.add_argument("--contract-table-headers", action="store_true")
    numeric.add_argument("--include-statement-pages", action="store_true")
    numeric.add_argument("--statement-context-limit", type=int, choices=range(1, 25), default=16)
    numeric.add_argument("--statement-context-policy", choices=["scope-all", "scope-and-label"], default="scope-all")
    numeric.add_argument("--include-scope-ranges", action="store_true")
    numeric.add_argument("--index-table-columns", action="store_true")
    numeric.add_argument("--output", type=Path)
    search = sub.add_parser("archive-search", help="Local lexical retrieval and company clarification; no model API")
    search.add_argument("question")
    search.add_argument("--aliases", required=True, type=Path)
    search.add_argument("--confirm-report", default="")
    search.add_argument("--query-views", choices=["none", "repeated-fields"], default="none",
                        help="Optional local retrieval views for repeated field lists")
    search.add_argument("--output", type=Path)
    args = parser.parse_args()
    logging.getLogger("haystack.components.preprocessors.recursive_splitter").setLevel(logging.ERROR)
    if args.command == "prepare":
        result = prepare_dataset()
    elif args.command == "sweep":
        config = json.loads(args.config.read_text(encoding="utf-8"))
        if config.get("benchmark") == "advanced-v1":
            from ragrag.benchmark import optimize
            result = optimize(args.name, args.config)
        else:
            result = sweep(args.name, args.config)
    elif args.command == "holdout":
        commitment = json.loads((ROOT / "runs" / args.name / "commitment.json").read_text(encoding="utf-8"))
        if commitment["config"].get("benchmark") == "advanced-v1":
            from ragrag.benchmark import holdout
            result = holdout(args.name, args.answers)
        else:
            result = evaluate_holdout(args.name, args.answers)
    elif args.command == "archive-search":
        from ragrag.archive import ArchiveRetriever, ScopeConfirmationError
        from ragrag.company_suggestions import company_clarification

        service = ArchiveRetriever(aliases_path=args.aliases,
                                   candidate={"rerank": False, "query_views": args.query_views}, edge_policy="facts")
        try:
            try:
                documents = service.search(args.question, confirmed_report_id=args.confirm_report)
                trace = dict(service.last_trace)
                result = company_clarification(trace) or {
                    "status": trace["status"], "retrieval": trace,
                    "documents": [doc.to_dict() for doc in documents[:8]], "usage": {}}
            except ScopeConfirmationError as error:
                result = {"status": "invalid_company_confirmation", "error": str(error), "usage": {}}
        finally:
            service.close()
        if args.output:
            write_json(args.output, result)
    elif args.command == "archive-calculate":
        from ragrag.numeric_qa import NumericQA
        from ragrag.recovered_sources import load_recovery_catalog

        manifests = args.recovered_manifest + (load_recovery_catalog(args.recovered_catalog)
                                               if args.recovered_catalog else [])
        with NumericQA(aliases_path=args.aliases, honor_pdf_page=args.honor_pdf_page,
                       recovered_manifests=manifests, selection_profile=args.selection_profile,
                       verify_statement_scope=args.verify_statement_scope,
                       contract_headers=args.contract_table_headers,
                       include_statement_pages=args.include_statement_pages,
                       statement_context_limit=args.statement_context_limit,
                       statement_context_policy=args.statement_context_policy,
                       include_scope_ranges=args.include_scope_ranges,
                       index_table_columns=args.index_table_columns) as service:
            result = service.ask(args.question, confirmed_report_id=args.confirm_report)
        if args.output:
            write_json(args.output, result)
    elif args.command == "archive-ask":
        from ragrag.archive_qa import ArchiveQA
        from ragrag.recovered_sources import load_recovery_catalog

        if args.reports and args.confirm_report:
            parser.error("Use either explicit comparison reports or a confirmed company candidate")
        manifests = args.recovered_manifest + (load_recovery_catalog(args.recovered_catalog)
                                               if args.recovered_catalog else [])
        with ArchiveQA(aliases_path=args.aliases, rerank=not args.no_rerank,
                       conservative_edges=args.conservative_edges,
                       recovered_manifests=manifests, prompt_profile=args.prompt_profile,
                       edge_policy=args.edge_policy, honor_pdf_page=args.honor_pdf_page,
                       context_pages=args.context_pages, max_loaded_reports=args.cache_reports) as service:
            if args.reports:
                result = service.compare(args.question, args.reports, pages_per_report=args.pages_per_report,
                                         capture_evidence=args.capture_evidence)
            else:
                result = service.ask(args.question, capture_evidence=args.capture_evidence,
                                     source_context=not args.no_source_context,
                                     confirmed_report_id=args.confirm_report)
        if args.output:
            write_json(args.output, result)
    else:
        root = ROOT / "runs" / args.run
        selection = json.loads((root / "selection.json").read_text(encoding="utf-8"))
        config = json.loads((root / "commitment.json").read_text(encoding="utf-8"))["config"]
        runtime = None
        if config.get("benchmark") == "advanced-v1":
            from ragrag.benchmark import ExperimentRuntime
            runtime = ExperimentRuntime(config)
            pages = runtime.pages
            system = runtime.system(selection["candidate"])
        else:
            pages = read_jsonl(ROOT / "data/prepared/cfqa-v1/pages.jsonl")
            documents, _ = build_chunks(pages, selection["candidate"])
            embeddings = EmbeddingService(config["embedding_dimensions"])
            system = RetrievalSystem(documents, selection["candidate"], config, embeddings)
        try:
            if args.command == "agent":
                from ragrag.agent import run_agent
                result = run_agent(args.question, system, {page["page_id"]: page for page in pages})
            else:
                generator = AnswerGenerator(config["generation_max_tokens"])
                try:
                    result = generator.answer(
                        args.question, system.search(args.question),
                        pages={page["page_id"]: page for page in pages},
                        top_k=config["context_top_k"], expand_pages=True,
                    )
                finally:
                    generator.close()
        finally:
            system.close()
            if runtime:
                runtime.close()
            else:
                embeddings.close()
        if args.output:
            write_json(args.output, result)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
