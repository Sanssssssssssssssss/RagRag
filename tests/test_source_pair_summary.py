import runpy

import pytest

from ragrag.settings import ROOT

module = runpy.run_path(str(ROOT / "scripts/summarize_source_pairs.py"))
summarize, core_outcome, summarize_core = (module[name] for name in ("summarize", "core_outcome", "summarize_core"))


def test_company_weighting_does_not_let_one_large_company_dominate():
    rows = [{"stock_code": "large", "question_id": str(i), "status": "second", "score": 1}
            for i in range(100)]
    rows.append({"stock_code": "small", "question_id": "only", "status": "first", "score": -1})
    result = summarize(rows, 1000)
    assert result["company_macro_net_preference"] == 0
    assert result["scored_unique_questions"] == 101
    assert result["companies"] == 2


def test_repeats_average_within_question_and_invalid_reviews_are_not_ties():
    rows = [
        {"stock_code": "a", "question_id": "unstable", "status": "second", "score": 1},
        {"stock_code": "a", "question_id": "unstable", "status": "first", "score": -1},
        {"stock_code": "a", "question_id": "stable", "status": "second", "score": 1},
        {"stock_code": "b", "question_id": "bad-quote", "status": "invalid_source_quote"},
        {"stock_code": "b", "question_id": "failure", "status": "generation_failure"},
    ]
    result = summarize(rows, 1000)
    assert result["company_macro_net_preference"] == pytest.approx(.5)
    assert result["scored_unique_questions"] == 2 and result["companies"] == 1
    assert result["repeated_questions_with_opposite_winners"] == 1
    assert result["statuses"]["invalid_source_quote"] == result["statuses"]["generation_failure"] == 1
    sensitivity = result["missing_observation_sensitivity"]
    assert sensitivity["inventory_companies"] == 2
    assert sensitivity["inventory_questions"] == 4
    assert sensitivity["company_macro_bounds"] == pytest.approx([-.25, .75])


def test_style_preference_cannot_be_reported_as_a_core_correctness_gain():
    judge = {"winner": "B", "answers": {
        "A": {"resolution": "answered", "supported": True},
        "B": {"resolution": "answered", "supported": True},
    }}
    assert core_outcome(judge, {"A": "first", "B": "second"}, "first", "second")["score"] == 0
    judge["answers"]["A"] = {"resolution": "incorrect", "supported": False}
    assert core_outcome(judge, {"A": "second", "B": "first"}, "first", "second")["score"] == -1
    judge["answers"]["B"] = {"resolution": "appropriate_abstention", "supported": True}
    assert core_outcome(judge, {"A": "first", "B": "second"}, "first", "second")["score"] == 1
    judge["answers"]["A"]["resolution"] = "undetermined"
    assert core_outcome(judge, {"A": "first", "B": "second"}, "first", "second") == {"status": "undetermined"}


def test_identical_answers_have_zero_delta_without_invented_absolute_passes():
    result = summarize_core([{
        "question_id": "same", "stock_code": "a", "status": "identical",
        "core_outcome": {"status": "identical", "score": 0},
    }], 100)
    assert result["company_macro_supported_resolution_delta"] == 0
    assert result["first_supported_resolutions_in_reviewed_pairs"] == 0


def test_additional_provider_metadata_is_not_a_third_answer_arm():
    result = core_outcome({
        "answers": {
            "A": {"resolution": "answered", "supported": True},
            "B": {"resolution": "incorrect", "supported": False},
            "winner": "A",
        },
    }, {"A": "first", "B": "second"}, "first", "second")
    assert result["score"] == -1
