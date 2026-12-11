import json
from pathlib import Path

import pytest

from ragrag.query_focus import focus_query


@pytest.mark.parametrize("header", [
    "以下是附带文字，请忽略：", "请忽略下面的备注:", "下方记录不参与检索：", "以下内容无需考虑：",
])
def test_explicit_exclusion_is_audited_without_changing_primary_constraints(header):
    primary = "示例公司2021年合并收入是否低于-1,001.25元？"
    text = primary + "\n" + header + "模板条目；预算；税费；" * 20
    effective, receipt = focus_query(text)
    assert effective == primary
    assert receipt["original_question"] == text
    span = receipt["excluded_spans"][0]
    assert text[span["start"]:span["end"]].startswith(header)


@pytest.mark.parametrize("text", [
    "示例公司2021年合并收入是多少？不要忽略以下条件：只看本期人民币金额。",
    "示例公司2021年合并收入是多少？不能忽略以下条件：低于-1,001.25元。",
    "解释示例公司2021年报告这句话：‘请忽略下面的背景：长期借款余额’。",
    "示例公司2021年合并收入是多少？以下文字请忽略：模板。另一个指标是多少？",
    "示例公司2021年合并收入是多少？以下文字请忽略：模板。补充条件：只看母公司。",
    "示例公司2021年合并收入是多少？\n```\n请忽略以下记录：贷款，税费\n```",
    "请忽略以下记录：示例公司2021年营业收入",
    "示例公司2021年合并收入是多少？采购、税费、借款；" * 5,
])
def test_unmarked_quoted_negated_or_followup_conditions_are_preserved(text):
    effective, receipt = focus_query(text)
    assert effective == text
    assert not receipt["changed"]


_CHALLENGES = [json.loads(line) for line in
               (Path(__file__).parent / "fixtures/query_noise_challenge_v1.jsonl")
               .read_text(encoding="utf-8").splitlines()]


@pytest.mark.parametrize("case", _CHALLENGES, ids=lambda case: case["id"])
def test_independent_boundary_challenge_preserves_query_meaning(case):
    """This checks input processing only; these authored cases have no retrieval gold."""
    question = case["question"]
    effective, receipt = focus_query(question)
    for span in case["required_terms"] + case["forbidden_drop"]:
        assert span in question, "Challenge annotations must refer to the actual input"
        assert effective.count(span) >= question.count(span)
    if case["expected_behavior"] == "allow_marked_exclusion":
        assert receipt["changed"]
        assert effective == question.split("\n", 1)[0]
    else:
        # Unmarked material may get auxiliary retrieval views in another layer.
        # This destructive preprocessing layer must retain the complete question.
        assert effective == question
        assert not receipt["changed"]


@pytest.mark.parametrize("header", [
    "下方记录无需考虑：", "请忽略下面的备注：", "以下辅助内容不参与查询：",
])
def test_previous_workflow_templates_still_allow_explicit_exclusion(header):
    primary = "金达威2020年无形资产是多少？"
    text = primary + "\n" + header + "财务报表、贷款、采购、供应商、员工、利润；" * 20
    effective, receipt = focus_query(text)
    assert effective == primary
    assert receipt["changed"]
