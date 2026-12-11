from copy import deepcopy

from ragrag.ocr_cell_layout import join_wrapped_cells


def fixtures():
    words = [
        {"text": "1,234,", "left": 10, "top": 10, "width": 70, "height": 20, "confidence": 99},
        {"text": "567.89", "left": 10, "top": 40, "width": 70, "height": 20, "confidence": 99},
        {"text": "相邻项目", "left": 120, "top": 20, "width": 70, "height": 20, "confidence": 99},
    ]
    cell = {"bbox": [5, 5, 95, 70], "status": "recognized", "words": deepcopy(words[:2])}
    return words, cell


def test_join_preserves_exact_fragments_and_unrelated_word():
    words, cell = fixtures()
    original = deepcopy(words)
    result, changes = join_wrapped_cells(words, [cell])
    assert words == original
    assert len(changes) == 1 and result[0]["text"] == "1,234,567.89"
    assert result[0]["source_fragments"] == original[:2] and result[1] == original[2]


def test_different_crop_digit_cannot_repair_original_recognition():
    words, cell = fixtures()
    cell["words"][1]["text"] = "568.89"
    result, changes = join_wrapped_cells(words, [cell])
    assert result == words and not changes


def test_separate_complete_amounts_and_border_crossing_are_not_joined():
    words, cell = fixtures()
    words[0]["text"], words[1]["text"] = "1,234.00", "567.89"
    cell["words"] = deepcopy(words[:2])
    assert not join_wrapped_cells(words, [cell])[1]
    words, cell = fixtures()
    words[0]["width"] = 100
    assert not join_wrapped_cells(words, [cell])[1]


def test_low_confidence_and_missing_closed_cell_proof_retain_original():
    words, cell = fixtures()
    cell["words"][1]["confidence"] = 70
    assert not join_wrapped_cells(words, [cell])[1]
    cell["status"] = "ink_without_recognized_text"
    assert not join_wrapped_cells(words, [cell])[1]
