"""Prepare untouched companies with explicit provenance and company-level splits."""

import argparse
import json
import re
import zipfile
from collections import Counter, defaultdict

from ragrag.artifacts import fingerprint, write_json, write_jsonl
from ragrag.prepare import archive_name, flatten_pages, parse_report, report_metadata
from ragrag.settings import ROOT


def prepare(name):
    destination = ROOT / "data/prepared" / name
    destination.mkdir(parents=True, exist_ok=False)
    excluded = set()
    for path in (ROOT / "data/prepared").glob("*/manifest.json"):
        manifest = json.loads(path.read_text(encoding="utf-8"))
        excluded.update(report["stock_code"] for report in manifest.get("reports", []))
    rejected = Counter()
    with zipfile.ZipFile(ROOT / "data/raw/alltxt.zip") as archive:
        catalog = {}
        for info in archive.infolist():
            meta = report_metadata(archive_name(info))
            if meta:
                catalog[(meta["stock_code"], meta["year"])] = (info, meta)
        groups = defaultdict(list)
        for original_split in ("train", "dev", "test"):
            rows = json.loads((ROOT / f"data/raw/cfqa/split_by_company_{original_split}.json").read_text(
                encoding="utf-8"))
            for row in rows:
                years = set(re.findall(r"(?:19|20)\d{2}", row["问题"]))
                code = str(row["股票代码"]).zfill(6)
                if len(years) != 1 or code in excluded:
                    continue
                year = next(iter(years))
                if (code, year) not in catalog:
                    continue
                meta = catalog[(code, year)][1]
                alias = re.sub(r"^\*?ST", "", row["公司"], flags=re.I).lower()
                if alias not in (meta["company"] + meta["company_full"]).lower():
                    rejected["company_code_name_mismatch"] += 1
                    continue
                gold = flatten_pages(row["答案出自"])
                if not gold or min(gold) < 1:
                    continue
                groups[(code, year)].append({**row, "original_split": original_split})
        accepted = {}
        for key, rows in groups.items():
            if len(rows) < 5:
                continue
            info, meta = catalog[key]
            pages, audit = parse_report(archive.read(info), meta)
            available = {page["page"] for page in pages}
            usable = [row for row in rows if set(flatten_pages(row["答案出自"])) <= available]
            if audit["parse_error_lines"] or len(usable) < 5:
                rejected["parse_or_available_gold_pages"] += 1
                continue
            accepted[key] = (pages, meta, audit, usable)
        companies = sorted({key[0] for key in accepted}, key=lambda code: fingerprint([name, "company", code]))
        if len(companies) < 20:
            raise ValueError("Too few unseen companies for this protocol")
        test_count = max(8, round(len(companies) * .28))
        dev_count = max(6, round(len(companies) * .23))
        assignments = {
            code: "test" if index < test_count else "dev" if index < test_count + dev_count else "train"
            for index, code in enumerate(companies)
        }
        all_pages, reports, queries = [], [], []
        for key in sorted(accepted):
            pages, meta, audit, usable = accepted[key]
            split = assignments[key[0]]
            usable.sort(key=lambda row: fingerprint([name, "question", row["id"]]))
            usable = usable[:16]
            all_pages.extend(pages)
            reports.append({**meta, **audit, "split": split, "questions": len(usable)})
            for row in usable:
                queries.append({
                    "id": f"cfqa-{row['id']}", "split": split, "original_split": row["original_split"],
                    "question": f"{row['公司']}：{row['问题']}", "original_question": row["问题"],
                    "company": row["公司"], "stock_code": key[0], "year": key[1], "answer": row["答案"],
                    "gold_pages": [f"{meta['report_id']}:{p}" for p in flatten_pages(row["答案出自"])],
                    "gold_page_groups": row["答案出自"],
                })
        assert len({row["id"] for row in queries}) == len(queries)
        queries.sort(key=lambda row: fingerprint([name, "order", row["id"]]))
        write_jsonl(destination / "pages.jsonl", all_pages)
        for split in ("train", "dev", "test"):
            write_jsonl(destination / f"{split}.jsonl", [row for row in queries if row["split"] == split])
        manifest = {
            "dataset": name, "reports": reports, "pages": len(all_pages),
            "questions": dict(Counter(row["split"] for row in queries)),
            "companies": dict(Counter(assignments.values())),
            "original_question_splits": dict(Counter(row["original_split"] for row in queries)),
            "corpus_hash": fingerprint(all_pages),
            "split_hashes": {split: fingerprint([q for q in queries if q["split"] == split])
                             for split in ("train", "dev", "test")},
            "selection": {"excluded_companies": sorted(excluded), "company_assignments": assignments,
                          "max_questions_per_report": 16, "seed": name},
            "exclusions": dict(rejected),
            "sources": {"cfqa_sha": "61c9ec3c4335d0411a1735cd228af8b3ead114fc",
                        "finglm_sha": "ff48a9dc5e6c7f9d9a9c6120024dccefd8cbaa80"},
            "boundary": "New internal company-level split of remaining public CFQA companies. Original published train/dev/test membership is retained in original_split but is not the experiment split. Multiple years of each company remain together. Reports only indexed, no QA text.",
        }
        write_json(destination / "manifest.json", manifest)
        print(json.dumps({key: manifest[key] for key in
                          ("dataset", "pages", "questions", "companies", "original_question_splits")}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", default="cfqa-v4")
    prepare(parser.parse_args().name)
