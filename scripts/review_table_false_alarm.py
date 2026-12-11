"""Source check of a judge that confused source-page and target-page row numbers."""

import json

from ragrag.artifacts import fingerprint, read_jsonl, write_json
from ragrag.settings import ROOT
from ragrag.table_context import annotate_table_context, cells, inherited_sources


def run():
    pages = [page for page in read_jsonl(ROOT / "data/prepared/cfqa-v4/pages.jsonl")
             if page["report_id"] == "688363-2019"]
    raw = {page["page_id"]: page for page in pages}
    annotated = {page["page_id"]: page for page in annotate_table_context(pages)[0]}
    references = inherited_sources(annotated["688363-2019:199"])
    header = next(ref for ref in references if ref["row_index"] == 25)
    unit = next(ref for ref in references if ref["row_index"] == 24)
    assert header["page_id"] == unit["page_id"] == "688363-2019:198"
    assert header["target_rows"] == unit["target_rows"] == list(range(2, 10))
    assert len(cells(header["text"])) == 4
    assert all(len(cells(raw["688363-2019:199"]["rows"][row]["text"])) == 4 for row in range(2, 10))
    assert raw["688363-2019:199"]["rows"][10]["text"] == "(2).出售商品/提供劳务情况表"
    source = [{"page_id": pid, "rows": [{"row": i, **row} for i, row in enumerate(raw[pid]["rows"])]}
              for pid in ("688363-2019:198", "688363-2019:199")]
    write_json(ROOT / "runs/longrun-20261021/inheritance-strict-v4/source-review.json", {
        "page_id": "688363-2019:199", "source_hash": fingerprint(source), "sources": source,
        "references": [header, unit], "assistant_review": "supported",
        "reason": "The judge assigned target rows 2-9 to source page 198. They belong to target page 199 "
                  "and are four-column purchase/service transaction rows continuing page 198 rows 24-26. "
                  "A new sale/service table starts at target row 10. Original judge result remains unchanged.",
        "boundary": "Assistant source inspection plus row/column boundary assertions, not an independent human audit.",
    })
    print(json.dumps({"source_checks": "passed", "review": "judge confused source and target pages"}))


if __name__ == "__main__":
    run()
