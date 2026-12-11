"""Public annual-report answering with inspectable retrieval and source receipts."""

from ragrag.archive import ArchiveRetriever, PageSelectionError, ReportParseError, ScopeConfirmationError
from ragrag.company_suggestions import company_clarification
from ragrag.evidence import assemble_evidence
from ragrag.generation import AnswerGenerator
from ragrag.table_context import annotate_table_context


class ArchiveQA:
    def __init__(self, *, aliases_path, rerank=True, conservative_edges=False, max_tokens=4096,
                 recovered_manifests=(), prompt_profile="baseline", edge_policy=None, honor_pdf_page=False,
                 max_loaded_reports=2, context_pages=8):
        if type(context_pages) is not int or not 1 <= context_pages <= 24:
            raise ValueError("Context pages must be between one and twenty-four")
        self.retriever = ArchiveRetriever(
            aliases_path=aliases_path, candidate={"rerank": rerank},
            conservative_edges=conservative_edges, recovered_manifests=recovered_manifests,
            edge_policy=edge_policy, honor_pdf_page=honor_pdf_page, max_loaded_reports=max_loaded_reports)
        self.max_tokens = max_tokens
        self.prompt_profile = prompt_profile
        self.context_pages = context_pages
        self.generator = None

    def ask(self, question, *, capture_evidence=False, source_context=True, confirmed_report_id=""):
        try:
            documents = (self.retriever.search(question, confirmed_report_id=confirmed_report_id)
                         if confirmed_report_id else self.retriever.search(question))
        except ScopeConfirmationError:
            return {"answer": "所选公司不属于当前问题的候选，请重新查询并确认公司与年份。",
                    "abstain": True, "citations": [], "status": "invalid_company_confirmation", "usage": {}}
        except PageSelectionError as error:
            return {"answer": str(error), "abstain": True, "citations": [],
                    "status": "invalid_pdf_page_request", "usage": {}}
        except ReportParseError as error:
            return {"answer": "该报告的原始提取内容不可用，需要先补齐原始 PDF 或解析结果。",
                    "abstain": True, "citations": [], "status": "source_unavailable",
                    "source_error": str(error), "usage": {}}
        trace = dict(self.retriever.last_trace)
        if not documents:
            clarification = company_clarification(trace)
            if clarification:
                return clarification
            if trace.get("report_id"):
                return {"answer": "已定位报告，但当前没有检索到与问题相关的可用证据。",
                        "abstain": True, "citations": [], "status": "insufficient_evidence",
                        "retrieval": trace, "usage": {}}
            return {"answer": "请在问题中指定一家公司的名称或股票代码，以及一个报告年份。",
                    "abstain": True, "citations": [], "status": trace["status"],
                    "retrieval": trace, "usage": {}}
        contexts, assembly = documents[:self.context_pages], None
        if source_context:
            pages = self.retriever.report_pages(trace["report_id"])
            annotated = {page["page_id"]: page for page in annotate_table_context(list(pages.values()))[0]}
            contexts, assembly = assemble_evidence(contexts, pages, annotated, top_k=self.context_pages)
        if self.generator is None:
            self.generator = AnswerGenerator(self.max_tokens, prompt_profile=self.prompt_profile)
        answer = self.generator.answer(
            trace.get("scope", {}).get("corrected_question", question), contexts,
            top_k=len(contexts), capture_evidence=capture_evidence)
        return {**answer, "status": "answered" if not answer["abstain"] else "insufficient_evidence",
                "retrieval": trace, "evidence_assembly": assembly,
                "retrieved_pages": [{"page_id": doc.meta["page_id"], "score": doc.score} for doc in documents],
                "candidate": self.retriever.candidate,
                "primary_context_pages": self.context_pages,
                "source_boundary": "Public historical annual reports; source extraction quality is recorded separately."}

    def compare(self, question, report_ids, *, pages_per_report=4, capture_evidence=False, source_context=False):
        """Retrieve each explicitly selected report with an equal primary-page allowance."""
        identifiers = list(dict.fromkeys(report_ids))
        if not 2 <= len(identifiers) <= 6:
            raise ValueError("Comparison requires two to six distinct report IDs")
        if type(pages_per_report) is not int or not 1 <= pages_per_report <= 8:
            raise ValueError("Primary pages per report must be between one and eight")
        unknown = [rid for rid in identifiers if rid not in self.retriever.archive.reports]
        if unknown:
            return {"answer": "部分指定报告不在当前资料库中，无法完成这组比较。", "abstain": True,
                    "citations": [], "status": "source_unavailable", "missing_report_ids": unknown, "usage": {}}
        contexts, traces, assemblies, failures = [], [], [], []
        for report_id in identifiers:
            try:
                documents = self.retriever.search(question, report_id=report_id)[:pages_per_report]
                trace = dict(self.retriever.last_trace)
                if not documents:
                    failures.append({"report_id": report_id, "reason": "no_retrieved_evidence"})
                    continue
                if any(doc.meta["report_id"] != report_id for doc in documents):
                    raise ValueError("Comparison evidence crossed its selected report boundary")
                if source_context:
                    pages = self.retriever.report_pages(report_id)
                    annotated = {page["page_id"]: page
                                 for page in annotate_table_context(list(pages.values()))[0]}
                    documents, receipt = assemble_evidence(
                        documents, pages, annotated, top_k=pages_per_report, max_source_pages=4)
                    assemblies.append({"report_id": report_id, **receipt})
                contexts.extend(documents)
                traces.append(trace)
            except (ReportParseError, PageSelectionError) as error:
                failures.append({"report_id": report_id, "reason": str(error)})
        if failures:
            return {"answer": "部分报告的正文或检索证据缺失，暂不能完成完整比较。", "abstain": True,
                    "citations": [], "status": "source_unavailable", "source_failures": failures,
                    "retrievals": traces, "usage": {}}
        if self.generator is None:
            self.generator = AnswerGenerator(self.max_tokens, prompt_profile=self.prompt_profile)
        answer = self.generator.answer(question, contexts, top_k=len(contexts), capture_evidence=capture_evidence)
        return {
            **answer, "status": "answered" if not answer["abstain"] else "insufficient_evidence",
            "report_ids": identifiers, "pages_per_report": pages_per_report,
            "retrievals": traces, "evidence_assemblies": assemblies,
            "source_reports": [self.retriever.archive.reports[rid] for rid in identifiers],
            "candidate": self.retriever.candidate, "scope_policy": "explicit-report-list-v1",
            "source_boundary": "Each report has its own citations and retrieval budget. Explicit report selection "
                               "does not establish compatible accounting scope or independently validate arithmetic.",
        }

    def close(self):
        if self.generator is not None:
            self.generator.close()
        self.retriever.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
