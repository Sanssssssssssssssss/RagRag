"""Source-only reasons for replacing damaged archive pages with PDF text."""

import re

NUMBER = re.compile(r"[+\-−]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?")
NUMERIC_RUN = re.compile(r"[+\-−]?\d[\d,.]*\d|[+\-−]?\d")


def _vertical_joins(native, malformed, seen):
    """Prove concatenation using nearby words in one PDF block and column."""
    words = []
    for row_index, row in enumerate(native["rows"]):
        for segment in row.get("ocr_segments", []):
            if not all(key in segment for key in ("left", "top", "width", "height", "block_num")):
                continue
            words.append((row_index, row.get("coordinate_frame", "horizontal"), segment))
    reasons = []
    for row_index, frame, first in words:
        text = first["text"].strip()
        if not NUMBER.fullmatch(text) or len(re.sub(r"\D", "", text)) < 2:
            continue
        right = first["left"] + first["width"]
        column = sorted(
            [(index, word) for index, other_frame, word in words
             if other_frame == frame and word["block_num"] == first["block_num"]
             and word["top"] > first["top"]
             and abs(word["left"] + word["width"] - right) <= 1
             and min(right, word["left"] + word["width"]) - max(first["left"], word["left"])
             >= .5 * min(first["width"], word["width"])],
            key=lambda item: item[1]["top"],
        )
        parts, rows, previous = [text], [row_index], first
        for index, word in column[:7]:
            value = word["text"].strip()
            if (not NUMBER.fullmatch(value) or len(re.sub(r"\D", "", value)) < 2
                    or word["top"] - previous["top"] > 3 * max(previous["height"], word["height"])):
                break
            parts.append(value)
            rows.append(index)
            joined = "".join(parts)
            if joined in malformed and joined not in seen:
                seen.add(joined)
                reasons.append({"reason": "native_column_proves_numeric_join",
                                "archive_token": joined, "native_tokens": list(parts),
                                "native_rows": list(rows), "native_block": first["block_num"],
                                "coordinate_frame": frame, "column_right": right})
            previous = word
    return reasons


def page_repair_reasons(original, native, *, include_vertical_joins=False):
    """Detect loss and prove numeric joins against consecutive native PDF words.

    This selects source pages; it never edits digits or infers missing values.
    Well-formed long integers remain untouched because their cell boundaries
    cannot be inferred from the archived text alone.
    """
    body = "\n".join(row["text"] for row in original["rows"]
                     if row["type"] not in {"页眉", "页脚"})
    native_text = "\n".join(row["text"] for row in native["rows"])
    old_chars = len(re.sub(r"\s+|[|]", "", body))
    native_chars = len(re.sub(r"\s+|[|]", "", native_text))
    reasons = []
    if native_chars >= 500 and old_chars < native_chars * .4:
        reasons.append({"reason": "severe_body_text_loss",
                        "archive_characters": old_chars, "native_characters": native_chars})
    malformed = {match.group() for match in NUMERIC_RUN.finditer(body)
                 if len(match.group()) >= 8 and not NUMBER.fullmatch(match.group())}
    seen = set()
    for row_index, row in enumerate(native["rows"]):
        tokens = [segment["text"].strip() for segment in row.get("ocr_segments", [])]
        for start, first in enumerate(tokens):
            if not NUMBER.fullmatch(first) or len(re.sub(r"\D", "", first)) < 2:
                continue
            parts = [first]
            for value in tokens[start + 1:start + 8]:
                if not NUMBER.fullmatch(value) or len(re.sub(r"\D", "", value)) < 2:
                    break
                parts.append(value)
                joined = "".join(parts)
                if joined in malformed and joined not in seen:
                    seen.add(joined)
                    reasons.append({"reason": "native_words_prove_numeric_join",
                                    "archive_token": joined, "native_tokens": list(parts),
                                    "native_row": row_index})
    if include_vertical_joins and malformed:
        reasons.extend(_vertical_joins(native, malformed, seen))
    archive_compact = re.sub(r"[^A-Za-z0-9\u4e00-\u9fff]", "", body)
    for row_index, row in enumerate(native["rows"]):
        if row.get("reading_rotation_degrees") not in {90, 180, 270}:
            continue
        for segment in row.get("ocr_segments", []):
            text = re.sub(r"[^A-Za-z0-9\u4e00-\u9fff]", "", segment["text"])
            if len(re.findall(r"[\u4e00-\u9fff]", text)) < 16:
                continue
            for start in sorted({0, max(0, len(text) // 2 - 10), max(0, len(text) - 20)}):
                anchor = text[start:start + 20]
                if (len(re.findall(r"[\u4e00-\u9fff]", anchor)) >= 12 and anchor not in archive_compact
                        and anchor[::-1] in archive_compact):
                    reasons.append({"reason": "native_direction_proves_reversed_prose",
                                    "native_anchor": anchor, "archive_anchor": anchor[::-1],
                                    "native_row": row_index, "coordinate_frame": row["coordinate_frame"]})
                    return reasons
    return reasons
