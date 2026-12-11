from ragrag.source_repair import page_repair_reasons


def page(text, tokens=()):
    return {"rows": [{"type": "text", "text": text,
                      "ocr_segments": [{"text": token} for token in tokens]}]}


def test_numeric_join_requires_exact_consecutive_native_words():
    original = page("银行存款美元747,3486.37504,764,344635,0336.98304,434,435")
    tokens = ["银行存款", "美元", "747,348", "6.3750", "4,764,344", "635,033", "6.9830", "4,434,435"]
    reasons = page_repair_reasons(original, page(" | ".join(tokens), tokens))
    assert reasons[0]["native_tokens"] == tokens[2:]
    # Different digits, intervening labels, and normal large integers cannot be split.
    assert not page_repair_reasons(original, page("", [*tokens[:-1], "4,434,436"]))
    assert not page_repair_reasons(page("113,143,154113,143,154"),
                                   page("", ["113,143,154", "另一项目", "113,143,154"]))
    assert not page_repair_reasons(page("20212020"), page("", ["2021", "2020"]))


def test_source_loss_requires_substantial_native_text():
    assert not page_repair_reasons(page("封面"), page("标题" * 20))
    assert page_repair_reasons(page("政策名称"), page("政策正文内容" * 100))[0]["reason"] == "severe_body_text_loss"


def test_vertical_join_requires_same_block_column_and_consecutive_values():
    def native(values=("25776.1", "1517.1"), *, block=31, right=340, gap=14):
        return {"rows": [
            {"type": "text", "text": value, "ocr_segments": [{
                "text": value, "left": (340 if i == 0 else right) - len(value) * 5,
                "top": 520 + i * gap, "width": len(value) * 5, "height": 10,
                "block_num": 31 if i == 0 else block,
            }]} for i, value in enumerate(values)]}

    original = page("境内境外 | 25776.11517.1")
    assert not page_repair_reasons(original, native())
    assert page_repair_reasons(original, native(), include_vertical_joins=True)[0][
        "native_tokens"] == ["25776.1", "1517.1"]
    for candidate in [
        native(block=32), native(right=350), native(gap=100),
        native(("25776.1", "1500.1")), native(("25776.1", "100.0", "1517.1")),
        native(("25776.1", "不适用", "1517.1")),
    ]:
        assert not page_repair_reasons(original, candidate, include_vertical_joins=True)
    assert not page_repair_reasons(page("20212020"), native(("2021", "2020")),
                                   include_vertical_joins=True)
