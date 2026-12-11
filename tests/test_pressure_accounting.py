"""Pressure accounting counterexamples; no retrieval workload or external calls."""

import runpy
import sys

import pytest

from ragrag.settings import ROOT

sys.path.insert(0, str(ROOT / "scripts"))
module = runpy.run_path(str(ROOT / "scripts/benchmark_pressure.py"))
summarize = module["summarize"]


def row(index, *, outcome="completed", expected="retrieve", recall=1., **overrides):
    item = {"index": index, "kind": "baseline", "outcome": outcome, "expected": expected,
            "scheduled_at": 10., "offered_at": 12., "reference_recall@8": recall,
            "reference_hit@8": float(recall > 0)}
    if outcome == "completed":
        item.update(error=None, pid=100, submitted_at=15., started_at=19., finished_at=21.,
                    observed_at=23., service_seconds=2., within_deadline=True, finished_from_start=21.,
                    wrong_report=False, scope_matches_reference=True, ranking_matches_reference=True,
                    correct_clarification=expected == "clarify", resolved="" if expected == "clarify" else "r",
                    cache_hit=True, network_attempts=0)
        item.update({"recall@8": recall, "hit@8": float(recall > 0)})
    item.update(overrides)
    return item


def summary(rows, **config):
    return summarize(rows, {"mode": "closed", "requests": len(rows), **config}, 5., 100., 200., 500., False)


def test_delivery_denominator_keeps_rejected_late_and_zero_recall_requests():
    rows = [row(0), row(1, within_deadline=False), row(2, outcome="rejected_queue_full"),
            row(3, kind="company_typo", recall=0.), row(4, expected="clarify"),
            row(5, outcome="expired_in_queue", expected="clarify")]
    result = summary(rows)
    assert result["completed_retrieval_cases"] == 3
    assert result["offered_retrieval_cases"] == 4
    assert result["completed_recall@8"] == pytest.approx(2/3)
    assert result["offered_reference_recall@8"] == .75
    assert result["offered_reference_hit@8"] == .75
    assert result["delivered_recall@8"] == result["delivered_hit@8"] == .25
    assert result["delivered_correct_clarification_rate"] == .5
    assert result["quality_by_kind"]["company_typo"]["offered_retrieval_cases"] == 1
    assert result["quality_by_kind"]["company_typo"]["delivered_recall@8"] == 0
    assert result["status"] == "complete"


def test_delay_components_do_not_count_generator_lateness_as_queue_time():
    result = summary([row(0)])
    assert result["generator_lateness_seconds"]["p50"] == 2
    assert result["queue_seconds"]["p50"] == 3
    assert result["dispatch_to_worker_seconds"]["p50"] == 4
    assert result["scheduled_to_worker_seconds"]["p50"] == 9
    assert result["end_to_end_seconds"]["p50"] == 13


def test_unsafe_scope_and_empty_nonclarification_are_not_successful_delivery():
    result = summary([row(0, wrong_report=True), row(1, expected="clarify", correct_clarification=False)])
    assert result["status"] == "quality_failed"
    assert result["delivered_recall@8"] == 0
    assert result["delivered_correct_clarification_rate"] == 0
    assert result["incorrect_clarifications"] == 1


def test_dispatch_error_is_counted_without_fabricating_execution_latency():
    result = summary([row(0), row(1, outcome="dispatch_failed", error="BrokenProcessPool")])
    assert result["errors"] == 1 and result["status"] == "quality_failed"
    assert result["service_seconds"]["samples"] == 1
    assert result["delivered_recall@8"] == .5


@pytest.mark.parametrize("rows", [[row(0)], [row(0), row(0)]])
def test_missing_or_duplicate_arrivals_cannot_be_a_complete_run(rows):
    result = summary(rows, requests=2)
    assert not result["inventory_valid"]
    assert result["status"] == "incomplete_inventory"


def test_expired_worker_entry_skips_the_retriever(monkeypatch):
    monkeypatch.setattr(module["time"], "perf_counter", lambda: 100.)
    result = module["request"]({}, scheduled_at=0., deadline=1.)
    assert result["outcome"] == "expired_before_execution"
    assert "recall@8" not in result


def test_empty_reference_selection_fails_instead_of_spinning():
    with pytest.raises(ValueError, match="No eligible"):
        module["schedule_cases"]([], {"reports": 2, "requests": 10, "mode": "closed"})
