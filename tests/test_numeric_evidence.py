from decimal import Decimal

import pytest

from ragrag.numeric_evidence import EvidenceCalculationError, calculate_from_evidence, parse_amount
from ragrag.table_context import annotate_table_context


def corpus(first="1,234.56", second="1,000.00"):
    pages = [
        {"page_id": "123456-2021:10", "report_id": "123456-2021", "page": 10,
         "rows": [{"type": "text", "text": "单位：元"},
                  {"type": "excel", "text": "项目 | 本期发生额 | 上期发生额"},
                  {"type": "excel", "text": "收入 | 100.00 | 80.00"}]},
        {"page_id": "123456-2021:11", "report_id": "123456-2021", "page": 11,
         "rows": [{"type": "excel", "text": f"其他收入 | {first} | {second}"}]},
    ]
    return ({p["page_id"]: p for p in pages},
            {p["page_id"]: p for p in annotate_table_context(pages)[0]})


def plan(operation, columns=(1, 2), **kwargs):
    return {"operation": operation, "cells": [
        {"page_id": "123456-2021:11", "row": 0, "column": col} for col in columns], **kwargs}


def test_decimal_sign_and_missing_value_boundaries():
    assert parse_amount("（1,234.56）") == Decimal("-1234.56")
    assert parse_amount("−0.25") == Decimal("-0.25")
    assert parse_amount("0.00") == 0
    for text in ["", "—", "-", "1,23.00", "123万元", "10%", "NaN", "(-1.00)"]:
        with pytest.raises(EvidenceCalculationError):
            parse_amount(text)


def test_verified_difference_percentage_and_unit_conversion():
    raw, annotated = corpus()
    difference = calculate_from_evidence(plan("difference"), raw, annotated, list(raw))
    assert difference["value"] == "234.56" and difference["unit"] == "元"
    assert difference["citations"] == ["123456-2021:10", "123456-2021:11"]
    growth = calculate_from_evidence(plan("percent_change"), raw, annotated, list(raw))
    assert growth["value"] == "23.46" and growth["unit"] == "%"
    conversion = calculate_from_evidence(plan("convert", (1,), target_unit="万元"),
                                         raw, annotated, list(raw))
    assert conversion["value"] == "0.12"
    lookup = calculate_from_evidence(plan("lookup", (1,), target_unit="元人民币"),
                                     raw, annotated, list(raw))
    assert lookup["value"] == "1234.56" and lookup["unit"] == "元"
    assert lookup["ignored_nonoperative_target_unit"] == "元人民币"


def test_foreign_unit_requires_visible_original_source():
    raw, annotated = corpus()
    with pytest.raises(EvidenceCalculationError, match="not provided"):
        calculate_from_evidence(plan("lookup", (1,)), raw, annotated, ["123456-2021:11"])


def test_blank_and_zero_denominator_never_become_fabricated_results():
    raw, annotated = corpus(first="", second="0.00")
    with pytest.raises(EvidenceCalculationError, match="not zero"):
        calculate_from_evidence(plan("lookup", (1,)), raw, annotated, list(raw))
    raw, annotated = corpus(first="100.00", second="0.00")
    with pytest.raises(EvidenceCalculationError, match="zero denominator"):
        calculate_from_evidence(plan("percent_change"), raw, annotated, list(raw))


def test_header_selection_and_duplicate_operands_are_rejected():
    raw, annotated = corpus()
    with pytest.raises(EvidenceCalculationError, match="Duplicate"):
        calculate_from_evidence(plan("sum", (1, 1)), raw, annotated, list(raw))
    bad = {"operation": "lookup", "cells": [{"page_id": "123456-2021:10", "row": 1, "column": 1}]}
    with pytest.raises(EvidenceCalculationError, match="validated table header"):
        calculate_from_evidence(bad, raw, annotated, list(raw))


def test_compact_currency_line_and_intermediate_continuation_proof():
    raw, _ = corpus()
    raw["123456-2021:10"]["rows"][0]["text"] = "单位：万元币种：人民币"
    raw["123456-2021:12"] = {
        "page_id": "123456-2021:12", "report_id": "123456-2021", "page": 12,
        "rows": [{"type": "excel", "text": "政府补助 | 500.00 | 400.00"}],
    }
    annotated = {p["page_id"]: p for p in annotate_table_context(list(raw.values()))[0]}
    selection = {"operation": "lookup", "cells": [{"page_id": "123456-2021:12", "row": 0, "column": 1}]}
    with pytest.raises(EvidenceCalculationError, match="intermediate"):
        calculate_from_evidence(selection, raw, annotated, ["123456-2021:10", "123456-2021:12"])
    answer = calculate_from_evidence(selection, raw, annotated, list(raw))
    assert answer["value"] == "500.00" and answer["unit"] == "万元"
    assert answer["citations"] == sorted(raw)


def test_explicit_headcount_unit_cannot_inherit_currency():
    raw, _ = corpus()
    raw["123456-2021:10"]["rows"][1]["text"] = "项目 | 人数(人) | 占比(%)"
    annotated = {p["page_id"]: p for p in annotate_table_context(list(raw.values()))[0]}
    with pytest.raises(EvidenceCalculationError, match="non-currency"):
        calculate_from_evidence(plan("lookup", (1,)), raw, annotated, list(raw))
    raw["123456-2021:10"]["rows"][1]["text"] = "项目 | 人数 | 占比"
    annotated = {p["page_id"]: p for p in annotate_table_context(list(raw.values()))[0]}
    with pytest.raises(EvidenceCalculationError, match="non-currency"):
        calculate_from_evidence(plan("lookup", (1,)), raw, annotated, list(raw))


def test_scanned_statement_date_columns_and_thousand_yuan_label():
    raw, _ = corpus()
    rows = raw["123456-2021:10"]["rows"]
    rows[0] = {"type": "页眉", "text": "人民币千元"}
    rows[1]["text"] = "项目 | 2021年12月31日 | 2020年12月31日"
    annotated = {p["page_id"]: p for p in annotate_table_context(list(raw.values()))[0]}
    result = calculate_from_evidence(plan("convert", (1,), target_unit="元"), raw, annotated, list(raw))
    assert result["value"] == "1234560.00" and result["currency"] == "CNY"
    assert result["cells"][0]["unit"] == "千元"


def test_separate_unit_currency_lines_and_cross_currency_arithmetic():
    raw, _ = corpus()
    first = raw["123456-2021:10"]
    first["rows"].insert(1, {"type": "text", "text": "币种：人民币"})
    other = {
        "page_id": "654321-2021:10", "report_id": "654321-2021", "page": 10,
        "rows": [{"type": "text", "text": "单位：元 币种：美元"},
                 {"type": "excel", "text": "项目 | 本期发生额 | 上期发生额"},
                 {"type": "excel", "text": "营业收入 | 50 | 40"}],
    }
    raw[other["page_id"]] = other
    annotated = {p["page_id"]: p for p in annotate_table_context(list(raw.values()))[0]}
    selection = {"operation": "sum", "cells": [
        {"page_id": "123456-2021:11", "row": 0, "column": 1},
        {"page_id": "654321-2021:10", "row": 2, "column": 1}]}
    with pytest.raises(EvidenceCalculationError, match="currencies"):
        calculate_from_evidence(selection, raw, annotated, list(raw))
    other["rows"][0]["text"] = "单位：元 币种：人民币"
    annotated = {p["page_id"]: p for p in annotate_table_context(list(raw.values()))[0]}
    result = calculate_from_evidence(selection, raw, annotated, list(raw))
    assert result["value"] == "1284.56" and result["currency"] == "CNY"
    other["rows"][0]["text"] = "单位：元"
    first["rows"].pop(1)
    annotated = {p["page_id"]: p for p in annotate_table_context(list(raw.values()))[0]}
    with pytest.raises(EvidenceCalculationError, match="Cross-table"):
        calculate_from_evidence(selection, raw, annotated, list(raw))


def test_unsupported_currency_and_unverified_ocr_are_not_exact_evidence():
    raw, _ = corpus()
    raw["123456-2021:10"]["rows"][0]["text"] = "单位：元 币种：澳元"
    annotated = {p["page_id"]: p for p in annotate_table_context(list(raw.values()))[0]}
    with pytest.raises(EvidenceCalculationError, match="unsupported"):
        calculate_from_evidence(plan("lookup", (1,)), raw, annotated, list(raw))
    raw, annotated = corpus()
    raw["123456-2021:11"]["extraction"] = {"method": "ocr"}
    with pytest.raises(EvidenceCalculationError, match="OCR cells"):
        calculate_from_evidence(plan("lookup", (1,)), raw, annotated, list(raw))


def test_exchange_rates_cannot_inherit_money_unit_but_exchange_effect_amount_can():
    raw, _ = corpus(first="7.8155")
    raw["123456-2021:10"]["rows"][1]["text"] = "项目 | 折算汇率 | 期末折算人民币余额"
    raw["123456-2021:11"]["rows"][0]["text"] = "欧元 | 7.8155 | 100.00"
    annotated = {p["page_id"]: p for p in annotate_table_context(list(raw.values()))[0]}
    with pytest.raises(EvidenceCalculationError, match="non-currency"):
        calculate_from_evidence(plan("lookup", (1,)), raw, annotated, list(raw))
    raw, _ = corpus()
    raw["123456-2021:11"]["rows"][0]["text"] = "四、汇率变动对现金及现金等价物的影响 | 1234.56 | 1000.00"
    annotated = {p["page_id"]: p for p in annotate_table_context(list(raw.values()))[0]}
    assert calculate_from_evidence(plan("lookup", (1,)), raw, annotated, list(raw))["value"] == "1234.56"


def test_malformed_model_operand_is_rejected_as_evidence_error():
    raw, annotated = corpus()
    with pytest.raises(EvidenceCalculationError, match="must be an object"):
        calculate_from_evidence({"operation": "lookup", "cells": [7]}, raw, annotated, list(raw))
