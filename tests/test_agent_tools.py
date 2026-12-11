import pytest

from ragrag.agent import calculate


def test_calculator_decimal_financial_arithmetic():
    assert calculate("(434695.96 - 400000) / 400000 * 100") == "8.6739900"
    assert calculate("0.1 + 0.2") == "0.3"


@pytest.mark.parametrize("expression", ["__import__('os').getcwd()", "2**100000", "[1,2]", "True+1"])
def test_calculator_rejects_executable_and_unbounded_expressions(expression):
    with pytest.raises(ValueError):
        calculate(expression)
