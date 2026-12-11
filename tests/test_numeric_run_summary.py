import runpy

from ragrag.settings import ROOT

classify = runpy.run_path(str(ROOT / "scripts/summarize_numeric_runs.py"))["category"]


def test_wrong_amount_refusal_and_alternate_source_are_distinct():
    case = {"expected_value": "100", "expected_unit": "元"}
    row = {"verified_correct": False, "result": {
        "status": "calculated_from_source_cells", "value": "100.00", "unit": "元"}}
    assert classify(row, case) == "same_value_different_source_needs_review"
    row["result"]["unit"] = "万元"
    assert classify(row, case) == "returned_wrong_value_or_unit"
    row["result"]["status"] = "calculation_not_supported"
    assert classify(row, case) == "refused_or_blocked"
    assert classify({"error": "RateLimitError"}, case) == "execution_error"
