"""Exact financial arithmetic over verified source cells selected by a model."""

import re
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation

from ragrag.cleaning import normalize
from ragrag.financial_units import SCALES, monetary_metadata
from ragrag.table_context import cells

_AMOUNT = re.compile(r"^[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?$")
_OTHER_UNIT = re.compile(r"[（(](?:元/股|人|股|%|吨|年|月|日|个|平方米)[)）]"
                         r"|人数|数量|股数|股本总数|占比|比例|税率|每股|每人|年限")
_NON_MONETARY_LABEL = re.compile(r"(?:汇率|利率|折现率|收益率|增长率|周转率|毛利率|净利率|天数|月数|年数)$")


class EvidenceCalculationError(ValueError):
    """The selected cells cannot support the requested calculation."""


def parse_amount(text):
    value = normalize(text).replace("−", "-")
    if value in {"", "-", "--", "—", "–", "/", "不适用", "未披露"}:
        raise EvidenceCalculationError("The source cell is blank or unavailable; it is not zero")
    negative = value.startswith("(") and value.endswith(")")
    if negative:
        value = value[1:-1]
        if value.startswith(("+", "-")):
            raise EvidenceCalculationError("Conflicting sign notation")
    if not _AMOUNT.fullmatch(value):
        raise EvidenceCalculationError("The source cell is not an unambiguous financial amount")
    try:
        result = Decimal(value.replace(",", ""))
    except InvalidOperation as error:
        raise EvidenceCalculationError("Invalid decimal amount") from error
    return -result if negative else result


def required_table_pages(page_id, row, raw_pages):
    """Include intermediate pages needed to inspect a multi-page continuation."""
    page = raw_pages[page_id]
    if page.get("extraction", {}).get("method") == "ocr":
        raise EvidenceCalculationError("OCR cells require an independently verified table transcription")
    references = row["header_sources"] + row["unit_sources"]
    first_page = min([page["page"]] + [raw_pages[ref["page_id"]]["page"] for ref in references])
    return {f"{page['report_id']}:{number}" for number in range(first_page, page["page"] + 1)}


def verified_cell(reference, raw_pages, annotated_pages, allowed_pages):
    page_id, row_index, column = reference["page_id"], reference["row"], reference["column"]
    if page_id not in allowed_pages or page_id not in raw_pages:
        raise EvidenceCalculationError("Selected page was not provided as evidence")
    if type(row_index) is not int or type(column) is not int or row_index < 0 or column < 1:
        raise EvidenceCalculationError("Invalid row or numeric column")
    page = raw_pages[page_id]
    if row_index >= len(page["rows"]):
        raise EvidenceCalculationError("Row is outside the source page")
    raw = page["rows"][row_index]
    if raw["type"] != "excel":
        raise EvidenceCalculationError("Selected row is not a source table")
    values = cells(raw["text"])
    if column >= len(values):
        raise EvidenceCalculationError("Column is outside the source row")
    row = next((item for item in annotated_pages[page_id]["rows"]
                if item["source_row"] == row_index), None)
    if row is None or row.get("context_kind") != "table_data" or not row["header_sources"]:
        raise EvidenceCalculationError("The row has no validated table header")
    required_pages = required_table_pages(page_id, row, raw_pages)
    if not required_pages <= set(allowed_pages):
        raise EvidenceCalculationError("Required header, unit, or intermediate continuation page was not provided")
    proofs = row["header_sources"] + row["unit_sources"]
    for proof in proofs:
        if proof["page_id"] not in allowed_pages:
            raise EvidenceCalculationError("Required header or unit source was not provided")
        if raw_pages[proof["page_id"]].get("extraction", {}).get("method") == "ocr":
            raise EvidenceCalculationError("OCR header or unit requires independently verified transcription")
        source = raw_pages[proof["page_id"]]["rows"][proof["row_index"]]["text"]
        if source != proof["raw_text"]:
            raise EvidenceCalculationError("A header or unit source changed")
    local_labels = [values[0]]
    for header in row["header_sources"]:
        header_cells = cells(header["text"])
        if len(header_cells) == len(values):
            local_labels.append(header_cells[column])
    if any(_OTHER_UNIT.search(label) or _NON_MONETARY_LABEL.search(normalize(label)) for label in local_labels):
        raise EvidenceCalculationError("The selected column has a non-currency unit")
    local = [monetary_metadata(text) for text in local_labels]
    general = [monetary_metadata(proof["text"]) for proof in row["unit_sources"]]
    units = {unit for metadata in local for unit in metadata[0]}
    if not units:
        units = {unit for metadata in general for unit in metadata[0]}
    if len(units) != 1:
        raise EvidenceCalculationError("The currency unit is missing or conflicting")
    currencies = {currency for metadata in local + general for currency in metadata[1]}
    if len(currencies) > 1 or any(metadata[2] for metadata in local + general):
        raise EvidenceCalculationError("The currency identity is conflicting or unsupported")
    return {
        "value": parse_amount(values[column]), "unit": next(iter(units)),
        "currency": next(iter(currencies), None), "table_id": row["table_id"],
        "page_id": page_id, "row": row_index, "column": column, "raw_cell": values[column],
        "row_label": values[0], "column_labels": local_labels[1:],
        "source_pages": sorted(required_pages),
    }


def calculate_from_evidence(plan, raw_pages, annotated_pages, allowed_pages, *, decimal_places=2):
    """Model chooses cells and operation; every value comes from the raw source."""
    if plan.get("abstain"):
        raise EvidenceCalculationError("The model did not select sufficient evidence")
    operation = plan.get("operation")
    references = plan.get("cells")
    if operation not in {"lookup", "difference", "sum", "percent_change", "convert"}:
        raise EvidenceCalculationError("Unsupported operation")
    if not isinstance(references, list) or not 1 <= len(references) <= 20:
        raise EvidenceCalculationError("Invalid cell selection")
    if any(not isinstance(ref, dict) for ref in references):
        raise EvidenceCalculationError("Each cell selection must be an object")
    count = 1 if operation in {"lookup", "convert"} else 2 if operation in {"difference", "percent_change"} else None
    if count is not None and len(references) != count:
        raise EvidenceCalculationError("Incorrect operand count")
    keys = [(ref.get("page_id"), ref.get("row"), ref.get("column")) for ref in references]
    if len(set(keys)) != len(keys):
        raise EvidenceCalculationError("Duplicate cells cannot be counted twice")
    selected = [verified_cell(ref, raw_pages, annotated_pages, set(allowed_pages)) for ref in references]
    units = {item["unit"] for item in selected}
    if len(units) != 1:
        raise EvidenceCalculationError("Operands have different units")
    currencies = {item["currency"] for item in selected}
    if len(currencies) != 1:
        raise EvidenceCalculationError("Operands have different or partially unknown currencies")
    if None in currencies and len({item["table_id"] for item in selected}) > 1:
        raise EvidenceCalculationError("Cross-table arithmetic requires explicit matching currencies")
    values = [item["value"] for item in selected]
    unit = selected[0]["unit"]
    if operation == "lookup":
        value = values[0]
    elif operation == "convert":
        value = values[0]
        target = plan.get("target_unit")
        if target not in SCALES:
            raise EvidenceCalculationError("Unsupported target currency unit")
        value *= SCALES[unit] / SCALES[target]
        unit = target
    elif operation == "sum":
        value = sum(values, Decimal(0))
    elif operation == "difference":
        value = values[0] - values[1]
    else:
        if values[1] == 0:
            raise EvidenceCalculationError("Percentage change has a zero denominator")
        value = (values[0] - values[1]) / values[1] * 100
        unit = "%"
    rounded = value.quantize(Decimal(1).scaleb(-decimal_places), rounding=ROUND_HALF_UP)
    return {
        "value": str(rounded), "unrounded_value": str(value), "unit": unit, "operation": operation,
        "currency": selected[0]["currency"],
        "cells": [{**item, "value": str(item["value"])} for item in selected],
        "citations": sorted({page for item in selected for page in item["source_pages"]}),
        "abstain": False, "arithmetic": "Decimal, ROUND_HALF_UP",
        **({"ignored_nonoperative_target_unit": plan["target_unit"]}
           if operation == "lookup" and plan.get("target_unit") else {}),
    }
