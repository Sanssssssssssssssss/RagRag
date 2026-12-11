import json
from pathlib import Path

import pytest
from haystack import Document

from ragrag.advanced import fuse_query_views
from ragrag.query_views import repeated_list_views


def test_views_keep_original_and_unique_postconditions_with_repeat_audit():
    primary = "示例公司2021年收入是多少？"
    fields = "采购、税费、员工、供应商；"
    condition = "只看母公司本期，单位万元，不要合并报表。"
    text = primary + fields * 5 + condition
    plan = repeated_list_views(text)
    assert plan["applied"] and plan["original"] == text
    assert plan["core"] == primary + condition
    assert plan["deduplicated"] == primary + fields + condition
    assert len(plan["repeated_spans"]) == 5
    assert all(text[s["start"]:s["end"]] == fields for s in plan["repeated_spans"])


@pytest.mark.parametrize("text", [
    "示例公司2021年收入是多少？" + "收入100元、税费10元、员工20人、借款3元；" * 6,
    "以下文字重复了几次？" + "采购、税费、员工、供应商；" * 6,
    "请解释这段原文：[" + "采购、税费、员工、供应商；" * 6 + "]",
    "示例公司2021年收入是多少？" + "收入、采购、员工、供应商；" * 2,
    "示例公司2021年收入是多少？" + "不要收入、采购、员工、供应商；" * 6,
    "示例公司2021年收入是多少？" + "收入、采购、员工、供应商；" * 2000,
    "金达威2020年收入多少？" + "母公司口径、人民币元、期末余额、审计后数据；" * 3,
    "金达威2020年：" + "无形资产、存货余额、应收账款、货币资金；" * 3 + "这四项是多少？",
    "金达威2020年：" + "北京、上海、深圳、广州；" * 3 + "各地区销售情况如何？",
    "金达威2020年各产品收入是多少？" + "维生素产品、辅酶产品、保健食品、原料药品；" * 3,
    "金达威2020年下列栏目总共列了多少回？" + "采购、税费、员工、供应商；" * 3,
    "金达威2020年报告里清单上的术语逐项解释一下。" + "采购、税费、员工、供应商；" * 3,
    "金达威2020年收入是多少？" + "采购、税费、员工、供应商；" * 3
    + "治理、审计、现金流、子公司；" * 3,
], ids=["amounts", "counting", "quoted", "two_repeats", "negation", "oversize", "scope", "four_items",
        "regions", "products", "column_count", "term_list", "mixed_protected"])
def test_structured_data_quotes_counts_negation_and_bounds_do_not_create_core_view(text):
    plan = repeated_list_views(text)
    assert not plan["applied"]
    assert plan["core"] == plan["original"] == text


def test_repeated_whitespace_variations_preserve_both_questions():
    first = "示例公司2021年的收入是多少？"
    second = "另外请查2020年的税费是多少？"
    text = first + "收入、采购、员工、供应商；" * 2 + "收入, 采购, 员工, 供应商；" + second
    plan = repeated_list_views(text)
    assert plan["applied"] and plan["core"] == first + second



CHALLENGES = [json.loads(line) for line in (Path(__file__).parent / "fixtures/query_noise_challenge_v1.jsonl")
              .read_text(encoding="utf-8").splitlines() if line.strip()]


@pytest.mark.parametrize("case", CHALLENGES, ids=lambda case: case["id"])
def test_independent_constraints_survive_added_repeated_field_views(case):
    noise = "采购、税费、员工、供应商；" * 5
    for text in (case["question"]+"\n"+noise, noise+"\n"+case["question"]):
        plan = repeated_list_views(text)
        assert plan["original"] == text
        assert all(term in plan["core"] for term in case["required_terms"]+case["forbidden_drop"])


@pytest.mark.parametrize("overlap", [False, True])
def test_original_pages_and_snippets_survive_a_full_core_pool(overlap):
    parents = {f"r:1:{i}": Document(id=f"r:1:{i}", content=f"page {i}",
                                  meta={"page_id": f"r:1:{i}", "report_id": "r:1"}) for i in range(60)}
    core = list(parents.values())[:48]
    original = [parents["r:1:1" if overlap else "r:1:59"], parents["r:1:58"]]
    original[0].meta["retrieval_snippets"] = ["full query evidence"]
    result, receipt = fuse_query_views(core, original, parents)
    ids = [d.meta["page_id"] for d in result]
    assert set(d.meta["page_id"] for d in original) <= set(ids[:8])
    assert len(ids) == len(set(ids)) == 48
    retained = next(d for d in result if d.meta["page_id"] == original[0].meta["page_id"])
    assert retained.meta["retrieval_snippets"][0] == "full query evidence"
    assert len(receipt["original_reserved_pages"]) == 2


def test_view_fusion_handles_empty_and_small_branches():
    doc = Document(id="r:1", content="one", meta={"page_id": "r:1", "report_id": "r"})
    result, receipt = fuse_query_views([], [doc], {doc.id: doc})
    assert [d.id for d in result] == [doc.id] and receipt["head_size"] == 1
    result, receipt = fuse_query_views([doc], [], {doc.id: doc})
    assert [d.id for d in result] == [doc.id] and not receipt["original_reserved_pages"]
    assert fuse_query_views([], [], {})[0] == []
