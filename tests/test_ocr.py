import pytest

from ragrag.ocr import parse_words, positioned_row, spatial_lines
from ragrag.structure import annotate_pages


def test_tsv_and_spatial_rows_keep_numbers_and_blank_cells_without_inventing_zero():
    tsv = ("level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\tleft\ttop\twidth\theight\tconf\ttext\n"
           "5\t1\t1\t1\t1\t1\t10\t20\t40\t12\t96\t营业收入\n"
           "5\t1\t2\t1\t1\t1\t200\t21\t40\t10\t88\t-1,234.50\n"
           "5\t1\t3\t1\t1\t1\t10\t45\t40\t12\t97\t营业成本\n")
    words = parse_words(tsv)
    rows = spatial_lines(words)
    assert len(rows) == 2
    assert rows[0]["text"] == "营业收入 -1,234.50"
    assert rows[0]["confidence_min"] == 88
    assert rows[1]["text"] == "营业成本"
    assert rows[0]["words"][1]["left"] == 200


def test_positioned_row_retains_missing_left_column_and_merged_numeric_source():
    row = {"text": "贷款 981,876", "ocr_segments": [
        {"text": "贷款", "left": 345, "top": 935, "width": 297, "height": 46},
        {"text": "981,876", "left": 2210, "top": 944, "width": 148, "height": 44},
    ]}
    result = positioned_row(row)
    assert "[x=2210..2358,y=944..988]981,876" in result
    assert result.count("]") == 2
    merged = {**row, "ocr_segments": [
        {"text": "46,629,888,43242,612,024,433", "left": 1700, "top": 900, "width": 500, "height": 40}
    ]}
    assert positioned_row(merged).endswith("46,629,888,43242,612,024,433")
    with pytest.raises(ValueError, match="rectangle"):
        positioned_row({**row, "ocr_segments": [{**row["ocr_segments"][0], "width": float("nan")}]})


def test_native_pdf_decimal_line_continuation_is_not_a_section_heading():
    page = {"report_id": "601668-2021", "page": 21, "page_id": "601668-2021:21",
            "extraction": {"method": "pdf_native"}, "rows": [
                {"type": "text", "text": "第三节管理层讨论与分析"},
                {"type": "text", "text": "1.业务情况"},
                {"type": "text", "text": "0.5 个百分点至73.2%;加权平均净资产收益率15.93%"},
            ]}
    rows = annotate_pages([page])[0]["rows"]
    assert rows[-1]["section_path"] == "第三节管理层讨论与分析 > 1.业务情况"
    assert rows[-1]["text"].startswith("0.5")
