"""Bounded continuation-page retrieval using document structure only."""

from collections import defaultdict


def build_continuation_links(annotated_pages):
    tables = defaultdict(dict)
    for page in annotated_pages:
        for row in page["rows"]:
            if (row.get("table_id") and row.get("header_sources")
                    and row.get("context_kind") in {"header", "table_data"}):
                tables[(page["report_id"], row["table_id"])][page["page"]] = page["page_id"]
    links = defaultdict(dict)
    for (_, table_id), pages in tables.items():
        for number, page_id in pages.items():
            for other_number, other_id in pages.items():
                delta = other_number - number
                if not delta or abs(delta) > 3:
                    continue
                if not all(i in pages for i in range(min(number, other_number), max(number, other_number) + 1)):
                    continue
                links[page_id].setdefault(other_id, {
                    "page_id": other_id, "distance": delta, "table_id": table_id,
                })
    return {page_id: list(neighbors.values()) for page_id, neighbors in links.items()}


def windowed_pages(ranked_pages, links, *, protected=6, anchors=2, max_neighbors=2, distance=1, direction="next"):
    if protected < 1 or anchors < 1 or max_neighbors < 0 or distance not in {1, 2, 3}:
        raise ValueError("Invalid continuation window")
    if direction not in {"next", "both"}:
        raise ValueError("Invalid continuation direction")
    ranked = list(dict.fromkeys(ranked_pages))
    prefix = ranked[:protected]
    additions = []
    for anchor in ranked[:min(anchors, protected)]:
        neighbors = [row for row in links.get(anchor, [])
                     if abs(row["distance"]) <= distance and (direction == "both" or row["distance"] > 0)]
        neighbors.sort(key=lambda row: (abs(row["distance"]), row["distance"] < 0, row["page_id"]))
        for neighbor in neighbors:
            if len(additions) >= max_neighbors:
                break
            if neighbor["page_id"] not in prefix:
                prefix.append(neighbor["page_id"])
                additions.append({**neighbor, "anchor": anchor,
                                  "already_retrieved": neighbor["page_id"] in ranked})
    return list(dict.fromkeys(prefix + ranked)), additions
