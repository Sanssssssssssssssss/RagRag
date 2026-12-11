from types import SimpleNamespace

import pytest
from haystack import Document

from ragrag.archive import ScopeConfirmationError
from ragrag.archive_qa import ArchiveQA
from ragrag.company_suggestions import company_clarification, one_edit_apart
from ragrag.numeric_qa import NumericQA
from ragrag.report_scope import ReportScope


def scope():
    return ReportScope({
        "600001-2021": {"company": "海星科技", "company_full": "海星科技股份有限公司",
                        "stock_code": "600001", "year": "2021"},
        "600002-2021": {"company": "海兴科技", "company_full": "海兴科技股份有限公司",
                        "stock_code": "600002", "year": "2021"},
        "600001-2020": {"company": "海星科技", "company_full": "海星科技股份有限公司",
                        "stock_code": "600001", "year": "2020"},
    })


@pytest.mark.parametrize(("left", "right", "expected"), [
    ("海星科计", "海星科技", True), ("海星技", "海星科技", True),
    ("海星科科技", "海星科技", True), ("海星技科", "海星科技", True),
    ("海星科技", "海星科技", False), ("海新科计", "海星科技", False),
])
def test_source_name_edit_boundaries(left, right, expected):
    assert one_edit_apart(left, right) is expected


def test_multiple_near_names_require_selection_and_confirmation_is_revalidated():
    resolver = scope()
    question = "海新科技：2021年营业收入多少？"
    pending = resolver.resolve(question)
    assert pending["report_id"] == ""
    assert {c["report_id"] for c in pending["company_candidates"]} == {"600001-2021", "600002-2021"}
    confirmed = resolver.confirm(question, "600002-2021")
    assert confirmed["report_id"] == "600002-2021"
    assert confirmed["corrected_question"] == "海兴科技:2021年营业收入多少?"
    assert company_clarification({"scope": pending})["status"] == "company_confirmation_required"
    assert company_clarification({"scope": confirmed}) is None
    with pytest.raises(ValueError):
        resolver.confirm(question, "600001-2020")
    with pytest.raises(ValueError):
        resolver.confirm(question.replace("2021", "2020"), "600001-2021")
    assert not resolver.resolve("海新科技和海星科技2021年收入分别是多少")["report_id"]
    assert "company_candidates" not in resolver.resolve("2021年净利润是多少")


def test_public_qa_and_calculator_return_choices_before_source_or_model_work():
    trace = {"report_id": "", "status": "explicit_company_and_year_required",
             "scope": scope().resolve("海新科技2021年收入")}
    retriever = SimpleNamespace(search=lambda _: [], last_trace=trace)
    for cls in (ArchiveQA, NumericQA):
        service = cls.__new__(cls)
        service.retriever = retriever
        result = service.ask("海新科技2021年收入")
        assert result["status"] == "company_confirmation_required"
        assert len(result["company_candidates"]) == 2
        assert result["abstain"] and result["usage"] == {}


@pytest.mark.parametrize("cls", [ArchiveQA, NumericQA])
def test_invalid_confirmation_returns_before_generator_initialization(cls):
    def reject(question, *, confirmed_report_id):
        raise ScopeConfirmationError("Not offered for this question")

    service = cls.__new__(cls)
    service.retriever = SimpleNamespace(search=reject)
    result = service.ask("海新科技2021年收入", confirmed_report_id="600001-2020")
    assert result["status"] == "invalid_company_confirmation"
    assert result["usage"] == {} and result["abstain"]


def test_confirmed_identity_reaches_answer_generation_with_selected_evidence():
    question = "海新科技2021年收入多少？"
    selected = "600002-2021"
    confirmed = scope().confirm(question, selected)
    document = Document(content="营业收入100元", meta={"page_id": selected+":1", "report_id": selected})
    calls = []

    def search(text, *, confirmed_report_id):
        assert text == question and confirmed_report_id == selected
        return [document]

    def answer(text, documents, **kwargs):
        calls.append((text, documents))
        return {"answer": "mock", "abstain": False, "citations": [], "usage": {}}

    service = ArchiveQA.__new__(ArchiveQA)
    service.retriever = SimpleNamespace(search=search, candidate={},
                                       last_trace={"report_id": selected, "scope": confirmed})
    service.context_pages = 8
    service.generator = SimpleNamespace(answer=answer)
    result = service.ask(question, confirmed_report_id=selected, source_context=False)
    assert result["status"] == "answered"
    assert calls == [("海兴科技2021年收入多少?", [document])]


def make_scope(names, year="2021"):
    return ReportScope({f"{i:06d}-{year}": {
        "company": name, "company_full": name+"股份有限公司", "stock_code": f"{i:06d}", "year": year,
    } for i, name in enumerate(names, 1)})


def test_two_character_deletion_keeps_every_ambiguous_source_candidate():
    resolver = make_scope(["海金星", "海银星", "海木星", "海信", "海星光学"])
    pending = resolver.resolve("海星2021年营业收入多少？")
    assert pending["report_id"] == ""
    assert {c["company"] for c in pending["company_candidates"]} == {"海金星", "海银星", "海木星"}
    assert pending["candidate_set_complete"]
    for candidate in pending["company_candidates"]:
        confirmed = resolver.confirm("海星2021年营业收入多少？", candidate["report_id"])
        assert confirmed["corrected_question"] == candidate["company"]+"2021年营业收入多少?"
    with pytest.raises(ValueError):
        resolver.confirm("海星2020年营业收入多少？", pending["company_candidates"][0]["report_id"])
    assert "company_candidates" not in resolver.resolve("海型2021年营业收入多少？")


def test_complete_tie_group_is_selectable_while_clarification_preview_is_bounded():
    names = ["科"+char+"科技" for char in "甲乙丙丁戊己庚辛壬癸"]
    resolver = make_scope(names)
    pending = resolver.resolve("科科技：2021年营业收入多少？")
    assert len(pending["company_candidates"]) == len(names)
    result = company_clarification({"scope": pending})
    assert result["candidate_count"] == 10
    assert result["answer"].count("2021年") == 5
    assert "10个" in result["answer"] and "不表示可信度" in result["answer"]
    last = pending["company_candidates"][-1]
    assert resolver.confirm("科科技：2021年营业收入多少？", last["report_id"])["report_id"] == last["report_id"]


def test_shared_exact_short_alias_is_confirmable_and_not_misreported_as_typo():
    reports = {
        "600001-2021": {"company": "甲方技术", "company_full": "甲方技术股份有限公司",
                        "stock_code": "600001", "year": "2021"},
        "600002-2021": {"company": "乙方技术", "company_full": "乙方技术股份有限公司",
                        "stock_code": "600002", "year": "2021"},
    }
    resolver = ReportScope(reports, {rid: [{"alias": "共用名称"}] for rid in reports})
    pending = resolver.resolve("共用名称2021年收入？")
    assert pending["report_id"] == "" and len(pending["company_candidates"]) == 2
    assert {c["edit_distance"] for c in pending["company_candidates"]} == {0}
    assert "对应多个报告" in company_clarification({"scope": pending})["answer"]
    assert resolver.confirm("共用名称2021年收入？", "600002-2021")["report_id"] == "600002-2021"


@pytest.mark.parametrize("question", [
    "不要查海星科技2021年收入", "不是海星科技2021年收入", "并非海星科技：2021年收入",
    "例子：“海星科技2021年收入是多少？”", '"海星科技"2021年收入',
    "```海星科技2021年收入```", "2021年例句‘海星科技收入多少’",
    "海星科技和海新科技2021年收入多少", "海星科技和不存在公司2021年收入多少",
    "2021年收入是多少", "收入2021年有多少", "公司2021年收入",
])
def test_unasserted_or_multiple_subjects_do_not_pick_a_report(question):
    result = scope().resolve(question)
    assert not result["report_id"]
    assert "company_candidates" not in result


def test_confirmed_subject_does_not_rewrite_a_quoted_row_label():
    question = "海新科技2021年年报，查表格“海新科技项目补贴”的数额"
    confirmed = scope().confirm(question, "600001-2021")
    assert confirmed["corrected_question"] == "海星科技2021年年报,查表格“海新科技项目补贴”的数额"
    assert scope().resolve("海星科技2021年年报，查表格“海兴科技补贴”的数额")["report_id"] == "600001-2021"


def test_pasted_field_list_before_subject_is_not_a_multi_company_request():
    noise = "财务报表、贷款、采购、供应商、员工、利润、营业收入、研发、风险；" * 12
    question = noise+"\n海星科技：2021年一年内到期的债务是多少？"
    assert scope().resolve(question)["report_id"] == "600001-2021"
    assert not scope().resolve(noise+"\n海星科技和海新科技2021年收入多少")["report_id"]


def test_inner_alias_cannot_hijack_an_explicit_misspelled_subject():
    resolver = make_scope(["鞍钢股份", "新钢股份", "创元科技", "科技股份有限公司"])
    pending = resolver.resolve("鞍新钢股份：2021年收入多少？")
    assert pending["report_id"] == "" and pending["status"] == "company_confirmation_required"
    assert {c["company"] for c in pending["company_candidates"]} == {"鞍钢股份", "新钢股份"}
    unknown = resolver.resolve("完全未知新钢股份：2021年收入多少？")
    assert not unknown["report_id"]
    full_name = resolver.resolve("创元新科技股份有限公司：2021年收入多少？")
    assert not full_name["report_id"]
    assert "000003-2021" in {c["report_id"] for c in full_name["company_candidates"]}


def test_two_reports_with_same_two_character_canonical_name_require_choice():
    resolver = make_scope(["海星", "海星"])
    pending = resolver.resolve("海星2021年收入？")
    assert pending["report_id"] == "" and len(pending["company_candidates"]) == 2
    assert all(c["edit_distance"] == 0 for c in pending["company_candidates"])


def test_explicit_title_and_format_examples_have_distinct_scope_roles():
    resolver = scope()
    assert resolver.resolve("查海星科技2021年年报中“海兴科技项目补助”这个表项，不要切换到海兴科技报告")[
        "report_id"] == "600001-2021"
    assert not resolver.resolve("2021年收入多少？附带案例仅供格式参考：海星科技、采购；海星科技、采购；")[
        "report_id"]
    assert resolver.resolve("海星科技2021年收入？附带案例仅供格式参考：海兴科技、采购；")[
        "report_id"] == ""
    assert resolver.resolve("海星科技2021年收入？附带案例仅供格式参考：海兴科技、采购；海兴科技、采购；")[
        "report_id"] == "600001-2021"
    for extra in ("。海兴科技也按同年口径查一遍。", "海兴科技也查一遍；海兴科技也查一遍；"):
        assert not resolver.resolve("海星科技2021年收入？附带案例仅供格式参考：海兴科技、采购；"+extra)[
            "report_id"]


@pytest.mark.parametrize("question", [
    "海星科技的营养保健品收入占2021年的营业收入比重", "海星科技知道2021年产品销售情况吗",
    "海星科技公司在2021年报告期承担的项目", "海星科技是否在2021年披露重大风险",
])
def test_known_subject_followed_by_predicate_is_not_an_unknown_company(question):
    assert scope().resolve(question)["report_id"] == "600001-2021"
    assert not scope().resolve("未知海星科技2021年营业收入")["report_id"]
