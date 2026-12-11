"""Remove generic references from a source-bound catalog, preserving parent provenance."""

import argparse
import json
from collections import defaultdict

from ragrag.artifacts import fingerprint, write_json
from ragrag.report_scope import ALIAS_POLICY_VERSION, distinctive_alias, trim_identity_labels
from ragrag.settings import ROOT


def run(args):
    source = ROOT / args.source
    original = json.loads(source.read_text(encoding="utf-8"))
    output = ROOT / args.output
    output.mkdir(parents=True, exist_ok=False)
    reports, rejected, adjusted, companies = {}, [], [], defaultdict(set)
    for rid, row in original["reports"].items():
        retained = []
        for reference in row.get("aliases", []):
            if reference["method"] == "labelled_short_name":
                alias = trim_identity_labels(reference["alias"])
                if alias != reference["alias"]:
                    adjusted.append({"report_id": rid, "before": reference["alias"], "after": alias,
                                     "page_id": reference["page_id"], "row_index": reference["row_index"]})
                    reference = {**reference, "alias": alias, "normalized_from_alias": reference["alias"]}
            if distinctive_alias(reference["alias"]):
                retained.append(reference)
                companies[reference["alias"]].add(rid.split("-")[0])
            else:
                rejected.append({"report_id": rid, **reference})
        reports[rid] = {**row, "aliases": retained}
    filtered = {
        "version": ALIAS_POLICY_VERSION, "archive_identity": original["archive_identity"],
        "parent_catalog": str(source.relative_to(ROOT)), "parent_catalog_hash": fingerprint(original),
        "reports": reports,
    }
    write_json(output / "aliases.json", filtered)
    write_json(output / "rejected-references.json", rejected)
    write_json(output / "adjusted-references.json", adjusted)
    collisions = [{"alias": alias, "companies": sorted(codes)} for alias, codes in companies.items()
                  if len(codes) > 1]
    collisions.sort(key=lambda row: (-len(row["companies"]), row["alias"]))
    write_json(output / "collisions.json", collisions)
    summary = {
        "reports": len(reports), "rejected_generic_references": len(rejected),
        "trimmed_metadata_labels": len(adjusted),
        "retained_references": sum(len(row["aliases"]) for row in reports.values()),
        "cross_company_alias_collisions": len(collisions),
        "boundary": "Filtering only removes generic aliases; source rows and hashes are preserved. "
                    "Legitimate shared names remain ambiguous and require a stock code.",
    }
    write_json(output / "summary.json", summary)
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True)
    parser.add_argument("--output", required=True)
    run(parser.parse_args())
