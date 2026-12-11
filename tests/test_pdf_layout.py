from collections import Counter

import pymupdf
import pytest

from ragrag.ocr import spatial_lines
from ragrag.pdf_layout import native_rows
from ragrag.source_repair import page_repair_reasons


@pytest.mark.parametrize("page_rotation", [0, 90])
def test_rotated_table_keeps_rows_columns_and_upright_header_separate(page_rotation):
    document = pymupdf.open()
    page = document.new_page(width=400, height=600)
    page.insert_text((30, 30), "HEADER")
    for x, label, first, second in [(100, "Assets", "100", "200"), (140, "Debt", "40", "30")]:
        for y, text in [(500, label), (350, first), (250, second)]:
            page.insert_text((x, y), text, rotate=90)
    page.set_rotation(page_rotation)
    rows, receipt = native_rows(page)
    table = [row for row in rows if row.get("coordinate_frame") == "rot90"]
    assert [row["text"] for row in table] == ["Assets 100 200", "Debt 40 30"]
    assert any(row["text"] == "HEADER" and row["coordinate_frame"] == "rot0" for row in rows)
    assert Counter(segment["text"] for row in rows for segment in row["ocr_segments"]) == Counter(
        word[4] for word in page.get_text("words"))
    assert receipt["rotated_characters"] > 0 and receipt["oblique_characters"] == 0
    for row in table:
        assert all(segment["source_direction"] == [0., -1.] for segment in row["ocr_segments"])
        assert [segment["left"] for segment in row["ocr_segments"]] == sorted(
            segment["left"] for segment in row["ocr_segments"])
    document.close()


def test_horizontal_pdf_keeps_previous_extraction_exactly():
    document = pymupdf.open()
    page = document.new_page()
    page.insert_text((40, 60), "Assets 1,234.50 2,345.60")
    old = []
    for left, top, right, bottom, text, block, line, word in page.get_text("words", sort=True):
        old.append({"text": text, "confidence": 100., "left": left, "top": top,
                    "width": right - left, "height": bottom - top,
                    "block_num": block, "par_num": line, "line_num": word})
    expected = [{"type": "text", "text": line["text"], "bbox": line["bbox"],
                 "ocr_segments": line["words"]} for line in spatial_lines(old)]
    assert native_rows(page)[0] == expected
    document.close()


def test_source_reversal_requires_long_matching_prose_and_known_direction():
    text = "对未到期担保合同报告期内已发生担保责任或有证据表明有可能承担连带"
    original = {"rows": [{"type": "text", "text": text[::-1]}]}
    row = {"type": "text", "text": text, "coordinate_frame": "rot90",
           "reading_rotation_degrees": 90, "ocr_segments": [{"text": text}]}
    assert page_repair_reasons(original, {"rows": [row]})[0]["reason"] == "native_direction_proves_reversed_prose"
    assert not page_repair_reasons({"rows": [{"type": "text", "text": text}]}, {"rows": [row]})
    assert not page_repair_reasons(original, {"rows": [{**row, "reading_rotation_degrees": 0}]})
