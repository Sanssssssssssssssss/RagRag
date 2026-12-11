import runpy

from ragrag.settings import ROOT

module = runpy.run_path(str(ROOT / "scripts/select_final_candidate.py"))


def outcome(delta, wins=5, losses=2):
    return {"company_macro_supported_resolution_delta": delta, "statuses": {"second": wins, "first": losses}}


def test_development_winner_cannot_override_training_regression_or_more_failed_calls():
    eligible = module["eligible"]
    assert not eligible(outcome(-.01), outcome(.05), 0, 0, 0, 0)
    assert not eligible(outcome(.03), outcome(.05), 0, 1 / 484, 0, 0)
    assert not eligible(outcome(.03, 2, 5), outcome(.05), 0, 0, 0, 0)
    assert eligible(outcome(.03), outcome(.05), 0, 0, 0, 0)


def test_near_tied_page_budgets_choose_lower_context_cost():
    choose = module["choose_budget"]
    candidates = [{"pages": 8, "eligible": True, "dev_delta": 0},
                  {"pages": 12, "eligible": True, "dev_delta": .025},
                  {"pages": 16, "eligible": True, "dev_delta": .03},
                  {"pages": 4, "eligible": False, "dev_delta": .05}]
    assert choose(candidates) == 12
