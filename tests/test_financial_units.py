from ragrag.financial_units import is_monetary_label, monetary_metadata


def test_explicit_scales_currency_and_unsupported_metadata():
    assert monetary_metadata("单位：百万元 币种：人民币") == ({"百万元"}, {"CNY"}, set())
    assert monetary_metadata("营业收入（美元）") == ({"元"}, {"USD"}, set())
    assert monetary_metadata("人民币千元") == ({"千元"}, {"CNY"}, set())
    assert monetary_metadata("期末余额(万元)") == ({"万元"}, set(), set())
    assert monetary_metadata("单位：元 币种：澳元") == ({"元"}, set(), {"澳元"})
    assert monetary_metadata("金额(元/股)") == (set(), set(), set())
    assert monetary_metadata("与美元公司的交易有关") == (set(), set(), set())
    assert is_monetary_label("人民币千元")
    assert not is_monetary_label("报告内数字均为人民币千元，特殊情况另作说明。")
