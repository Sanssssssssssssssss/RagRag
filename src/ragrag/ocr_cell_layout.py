"""Conservative joining of wrapped decimal fragments within observed image cells."""

import re

_DECIMAL = re.compile(r"^[+\-−]?(?:\d{1,3}(?:,\d{3})+|\d+)\.\d{2}$")
_FRAGMENT = re.compile(r"^[\d,.+\-−]+$")


def _compact(text):
    return re.sub(r"\s+", "", text)


def _bounds(word):
    return word["left"], word["top"], word["left"] + word["width"], word["top"] + word["height"]


def wrapped_cell_join(words, cell, *, min_confidence=90):
    """Return exact source indices only when cell-crop OCR agrees character for character."""
    if cell.get("status") != "recognized" or not cell.get("words"):
        return None
    x0, y0, x1, y1 = cell["bbox"]
    selected = []
    for index, word in enumerate(words):
        left, top, right, bottom = _bounds(word)
        if not (x0 <= (left + right) / 2 <= x1 and y0 <= (top + bottom) / 2 <= y1):
            continue
        if left < x0 - 3 or right > x1 + 3 or top < y0 - 3 or bottom > y1 + 3:
            return None
        selected.append((index, word))
    selected.sort(key=lambda item: (item[1]["top"], item[1]["left"]))
    if not 2 <= len(selected) <= 4:
        return None
    fragments = [_compact(word["text"]) for _, word in selected]
    if any(not _FRAGMENT.fullmatch(text) for text in fragments):
        return None
    if any(word["confidence"] < min_confidence for _, word in selected):
        return None
    # A closed cell can contain several separate amounts. Valid complete amounts
    # or integers alone do not establish a line wrap.
    if not any(("," in text and not _DECIMAL.fullmatch(text)) or text.endswith(".") for text in fragments[:-1]):
        return None
    joined = "".join(fragments)
    if not _DECIMAL.fullmatch(joined):
        return None
    for (_, upper), (_, lower) in zip(selected, selected[1:]):
        if lower["top"] - upper["top"] < .65 * min(upper["height"], lower["height"]):
            return None
    crop_words = sorted(cell["words"], key=lambda word: (word["top"], word["left"]))
    if any(word["confidence"] < min_confidence for word in crop_words):
        return None
    if "".join(_compact(word["text"]) for word in crop_words) != joined:
        return None
    left = min(word["left"] for _, word in selected)
    top = min(word["top"] for _, word in selected)
    right = max(word["left"] + word["width"] for _, word in selected)
    bottom = max(word["top"] + word["height"] for _, word in selected)
    return {
        "indices": [index for index, _ in selected], "text": joined, "cell": cell,
        "word": {
            **selected[0][1], "text": joined, "left": left, "top": top,
            "width": right - left, "height": bottom - top,
            "confidence": min(word["confidence"] for word in crop_words + [word for _, word in selected]),
            "source_fragments": [word for _, word in selected],
            "closed_cell_bbox": cell["bbox"],
            "layout_method": "closed-cell-vertical-decimal-conservation-v1",
        },
    }


def join_wrapped_cells(words, cells, *, min_confidence=90):
    used, replacements, changes = set(), {}, []
    for cell in cells:
        change = wrapped_cell_join(words, cell, min_confidence=min_confidence)
        if change is None or used.intersection(change["indices"]):
            continue
        used.update(change["indices"])
        replacements[min(change["indices"])] = change["word"]
        changes.append(change)
    output = []
    for index, word in enumerate(words):
        if index in replacements:
            output.append(replacements[index])
        elif index not in used:
            output.append(word)
    return output, changes
