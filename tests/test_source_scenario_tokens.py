import runpy
import sys

from ragrag.settings import ROOT

sys.path.insert(0, str(ROOT / "scripts"))
present = runpy.run_path(str(ROOT / "scripts/benchmark_source_scenarios.py"))["raw_token_present"]


def test_numeric_token_boundaries_preserve_signs_and_fractional_digits():
    assert present("4.46%", "融资成本约4.46%,较去年末下降31个基点")
    assert present("1,234.56", "合计1,234.56,已审计。")
    assert not present("4.46", "-4.46")
    assert not present("4.46", "14.46")
    assert not present("4.46", "4.460")
    assert not present("234.56", "1,234.56")
    assert not present("1,234", "1,234,567")
    assert not present("4.46%", "4.46%%")
