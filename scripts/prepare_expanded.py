"""Create a new company-disjoint benchmark without reusing exposed companies."""

import json

from ragrag.prepare import prepare_dataset
from ragrag.settings import ROOT

previous = json.loads((ROOT / "data/prepared/cfqa-v1/manifest.json").read_text(encoding="utf-8"))
excluded = {report["stock_code"] for report in previous["reports"]}
manifest = prepare_dataset(
    (12, 8, 12), (96, 64, 96), dataset_name="cfqa-v2", exclude_companies=excluded,
    questions_per_report=8, one_report_per_company=True,
)
print(json.dumps({"pages": manifest["pages"], "reports": len(manifest["reports"]),
                  "questions": manifest["questions"], "excluded_companies": sorted(excluded)}, indent=2))
