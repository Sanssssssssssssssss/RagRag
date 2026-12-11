"""Preserve native PDF words while separating their cardinal reading directions."""

from collections import defaultdict

import pymupdf

from ragrag.ocr import spatial_lines

_DIRECTIONS = {(1, 0): 0, (0, -1): 90, (-1, 0): 180, (0, 1): 270}


def _word(record):
    left, top, right, bottom, text, block, line, word = record
    return {"text": text, "confidence": 100., "left": left, "top": top,
            "width": right - left, "height": bottom - top,
            "block_num": block, "par_num": line, "line_num": word}


def _transform_box(box, rotation, width, height):
    left, top, right, bottom = box
    if rotation == 90:
        return height - bottom, left, height - top, right
    if rotation == 180:
        return width - right, height - bottom, width - left, height - top
    if rotation == 270:
        return top, width - right, bottom, width - left
    return left, top, right, bottom


def native_rows(page):
    """Use separate coordinate frames for rotated body text and upright headers.

    Source word text and original rectangles are retained. Ordinary horizontal
    pages follow the previous extraction path exactly. Oblique text is retained
    with a diagnostic frame, without guessing its reading rotation.
    """
    textpage = page.get_textpage(flags=pymupdf.TEXTFLAGS_WORDS)
    directions = {
        (block["number"], index): tuple(line["dir"])
        for block in textpage.extractDICT()["blocks"] if "lines" in block
        for index, line in enumerate(block["lines"])
    }
    if all(abs(x - 1) < 1e-4 and abs(y) < 1e-4 for x, y in directions.values()):
        words = [_word(word) for word in page.get_text("words", sort=True)
                 if word[2] > word[0] and word[3] > word[1]]
        return [{"type": "text", "text": line["text"], "bbox": line["bbox"],
                 "ocr_segments": line["words"]} for line in spatial_lines(words)], {
                     "policy": "cardinal-reading-frames-v1", "frames": [], "rotated_characters": 0,
                     "oblique_characters": 0, "source_page_rotation": page.rotation,
                 }
    bounds = page.rect * page.derotation_matrix
    groups, frame_info = defaultdict(list), {}
    for record in textpage.extractWORDS():
        if record[2] <= record[0] or record[3] <= record[1]:
            continue
        direction = directions[(record[5], record[6])]
        cardinal = next((rotation for vector, rotation in _DIRECTIONS.items()
                         if abs(direction[0] - vector[0]) < 1e-4 and abs(direction[1] - vector[1]) < 1e-4), None)
        frame = f"rot{cardinal}" if cardinal is not None else f"oblique_{direction[0]:.4f}_{direction[1]:.4f}"
        left, top, right, bottom = _transform_box(record[:4], cardinal, bounds.width, bounds.height)
        word = {**_word(record), "left": left, "top": top, "width": right - left, "height": bottom - top,
                "source_bbox": list(record[:4]), "source_direction": list(direction)}
        groups[frame].append(word)
        frame_info[frame] = {"frame": frame, "reading_rotation_degrees": cardinal,
                             "source_direction": list(direction), "unit": "PDF points"}
    order = sorted(groups, key=lambda frame: (-sum(len(word["text"]) for word in groups[frame]), frame))
    rows = []
    for frame in order:
        for line in spatial_lines(groups[frame]):
            rows.append({"type": "text", "text": line["text"], "bbox": line["bbox"],
                         "ocr_segments": line["words"], "coordinate_frame": frame,
                         "reading_rotation_degrees": frame_info[frame]["reading_rotation_degrees"]})
    return rows, {
        "policy": "cardinal-reading-frames-v1", "frames": [frame_info[frame] for frame in order],
        "rotated_characters": sum(len(word["text"]) for frame, words in groups.items()
                                  if frame_info[frame]["reading_rotation_degrees"] in {90, 180, 270} for word in words),
        "oblique_characters": sum(len(word["text"]) for frame, words in groups.items()
                                  if frame_info[frame]["reading_rotation_degrees"] is None for word in words),
        "source_page_rotation": page.rotation,
    }
