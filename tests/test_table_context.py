from ragrag.structure import structured_chunks
from ragrag.table_context import annotate_table_context, inherited_sources, is_header_row


def page(number, rows, report="123456-2021"):
    return {"page_id": f"{report}:{number}", "report_id": report, "page": number,
            "rows": [{"type": kind, "text": text} for kind, text in rows]}


def test_financial_data_and_long_commitments_are_not_headers():
    assert not is_header_row("专业密集型产业培育项目补助资金 | 100,000.00 |")
    assert not is_header_row("募集资金投资项目实施方式调整情况 | 不适用")
    assert not is_header_row("营业收入 | -125.25 | 100.00")
    assert is_header_row("产生其他收益的来源 | 本期发生额 | 上期发生额")
    assert is_header_row("项目 | 2021年 | 2020年")
    assert is_header_row(" | 2019年末 | 2018年末 | 减 | 2017年末")
    assert not is_header_row("关于签署日常关联交易协议的公告 | 2019年04月09日 | 巨潮资讯网")
    assert not is_header_row(" | 独立董 | | | | 2019年 | 2022年 | | | | |")
    assert not is_header_row("2021-09-26 | 审议通过融资租赁业务 | 审计委员会意见 | /")
    assert not is_header_row("应收票据 | | 摊余成本 | | | 应收票据 | | 摊余成本 | |")
    assert not is_header_row("报告期末已审批的担保额度合计（B3） | | 报告期末实际担保余额合计（B4）")
    assert not is_header_row("异味改善婴儿拉拉裤的设计开发 | 项目验收 | 项目验收完结")


def test_contract_classification_header_preserves_blank_segment_column():
    raw = [page(10, [
        ("text", "单位：元币种：人民币"),
        ("excel", "合同分类 | 分部 | 合计"),
        ("excel", "商品类型 | | 22,759,059,282.01"),
        ("excel", "蚝油 | | 4,112,934,207.41"),
    ])]
    assert not is_header_row("合同分类 | 分部 | 合计")
    annotated, _ = annotate_table_context(raw, contract_headers=True)
    row = annotated[0]["rows"][-1]
    assert row["header_sources"][0]["raw_text"] == "合同分类 | 分部 | 合计"
    assert row["unit_sources"][0]["raw_text"] == "单位：元币种：人民币"
    assert not is_header_row("合同分类 | | 1234.56", contract_headers=True)
    assert not is_header_row("合同分类 | 合同已执行 | 不适用", contract_headers=True)


def test_header_unit_and_negative_values_survive_a_real_continuation():
    raw = [page(10, [("text", "67、其他收益"), ("text", "单位：万元"),
                     ("excel", "项目 | 本期发生额 | 上期发生额"), ("excel", "政府补助 | 100 | 80")]),
           page(11, [("excel", "其他补助 | -125.25 | 100.00")])]
    annotated, _ = annotate_table_context(raw)
    refs = inherited_sources(annotated[1])
    assert {ref["text"] for ref in refs} == {"单位:万元", "项目 | 本期发生额 | 上期发生额"}
    assert all(ref["page_id"] == "123456-2021:10" for ref in refs)
    assert annotated[1]["rows"][0]["text"] == "其他补助 | -125.25 | 100.00"
    assert all(ref["raw_text"] == raw[0]["rows"][ref["row_index"]]["text"] for ref in refs)


def test_new_heading_and_nonfinancial_table_stop_currency_inheritance():
    raw = [page(10, [("text", "单位：元"), ("excel", "项目 | 期末余额"),
                     ("excel", "货币资金 | 100.00")]),
           page(11, [("text", "三、公司基本情况"), ("excel", "股东名称 | 持股数量（股）"),
                     ("excel", "甲公司 | 1000")])]
    annotated, _ = annotate_table_context(raw)
    assert not inherited_sources(annotated[1])
    assert not annotated[1]["rows"][-1]["unit_sources"]


def test_different_column_counts_gaps_and_reports_block_inheritance():
    raw = [page(10, [("text", "单位：元"), ("excel", "项目 | 本期 | 上期"),
                     ("excel", "收入 | 100 | 80")]),
           page(11, [("excel", "专利权 | 10年")]),
           page(13, [("excel", "收入 | 50 | 40")]),
           page(14, [("excel", "收入 | 30 | 20")], report="654321-2021")]
    annotated, _ = annotate_table_context(raw)
    assert all(not inherited_sources(p) for p in annotated[1:])


def test_blank_values_stay_blank_and_checkbox_keeps_its_local_subject():
    raw = [page(20, [("text", "员工持股计划情况"), ("text", "□适用√不适用"),
                     ("text", "研发投入情况"), ("excel", "项目 | 本期 | 上期"),
                     ("excel", "资本化研发投入 |  | ")])]
    annotated, counts = annotate_table_context(raw)
    assert counts["bound_checkboxes"] == 1
    assert annotated[0]["rows"][1]["checkbox_subject_source"]["raw_text"] == "员工持股计划情况"
    assert annotated[0]["rows"][-1]["text"] == "资本化研发投入 | |"


def test_strict_chunks_remove_stale_currency_after_a_new_section():
    raw = [page(10, [("text", "单位：元"), ("excel", "项目 | 期末余额"),
                     ("excel", "货币资金 | 100.00")]),
           page(11, [("text", "三、公司基本情况"), ("excel", "股东名称 | 持股数量（股）"),
                     ("excel", "甲公司 | 1000")])]
    for p in raw:
        p.update(company="示例", company_full="示例股份有限公司", stock_code="123456", year="2021")
    legacy = structured_chunks(raw)[0]
    strict = structured_chunks(raw, context_policy="strict")[0]
    assert any("单位:元" in doc.content for doc in legacy if doc.meta["page"] == 11)
    assert all("单位:元" not in doc.content for doc in strict if doc.meta["page"] == 11)
    assert any("1000" in doc.content for doc in strict if doc.meta["page"] == 11)


def test_split_header_and_row_binding_stop_at_the_next_table():
    raw = [page(10, [("text", "单位：元"),
                     ("excel", " | | | 计入当期损益的金额"),
                     ("excel", "种类 | 金额 | 列报项目 | "),
                     ("excel", "政府补助 | 100 | 其他收益 | 100")]),
           page(11, [("excel", "其他补助 | 50 | 其他收益 | 50"),
                     ("text", "7、股东情况"),
                     ("excel", "股东名称 | 持股数量"),
                     ("excel", "甲公司 | 1000")])]
    annotated, _ = annotate_table_context(raw)
    refs = inherited_sources(annotated[1])
    assert any("计入当期损益" in ref["text"] for ref in refs)
    assert all(ref["target_rows"] == [0] for ref in refs)
    assert not annotated[1]["rows"][-1]["unit_sources"]


def test_identical_unit_in_another_table_does_not_hide_continuation_source():
    raw = [page(10, [("text", "单位：元"), ("excel", "项目 | 期末余额"),
                     ("excel", "货币资金 | 100.00")]),
           page(11, [("excel", "应收账款 | 50.00"),
                     ("text", "二、其他项目"), ("text", "单位：元"),
                     ("excel", "项目 | 期末余额"), ("excel", "存货 | 30.00")])]
    annotated, _ = annotate_table_context(raw)
    refs = inherited_sources(annotated[1])
    assert {ref["text"] for ref in refs} == {"单位:元", "项目 | 期末余额"}
    assert all(ref["target_rows"] == [0] for ref in refs)
