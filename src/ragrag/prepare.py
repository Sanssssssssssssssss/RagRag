"""Select public annual reports and preserve independent CFQA company splits."""

import ast
import hashlib
import json
import re
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

from ragrag.artifacts import fingerprint, write_json, write_jsonl
from ragrag.settings import ROOT

ZIP_URL = "https://sail-moe.oss-cn-hangzhou.aliyuncs.com/open_data/hackathon_chatglm_fintech/alltxt.zip"


def archive_name(info: zipfile.ZipInfo) -> str:
    if info.flag_bits & 0x800:
        return info.filename
    try:
        return info.filename.encode("cp437").decode("utf-8")
    except (UnicodeError, LookupError):
        return info.filename


def report_metadata(name: str) -> dict | None:
    parts = Path(name).stem.split("__")
    if len(parts) != 6 or not re.fullmatch(r"\d{6}", parts[2]):
        return None
    return {"company_full": parts[1], "stock_code": parts[2], "company": parts[3],
            "year": parts[4][:4], "report_id": f"{parts[2]}-{parts[4][:4]}", "filename": name}


def flatten_pages(value) -> list[int]:
    if isinstance(value, int):
        return [value]
    if isinstance(value, list):
        return sorted({page for child in value for page in flatten_pages(child)})
    return []


def parse_report(raw: bytes, meta: dict) -> tuple[list[dict], dict]:
    pages = defaultdict(list)
    errors = []
    empty_records = []
    for number, line in enumerate(raw.decode("utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            try:
                row = ast.literal_eval(line)
            except (ValueError, SyntaxError):
                errors.append(number)
                continue
        if row == {}:
            empty_records.append(number)
            continue
        if not isinstance(row, dict) or type(row.get("page")) is not int or row["page"] < 1:
            errors.append(number)
            continue
        inside = row.get("inside", "")
        if row.get("type") == "excel" and isinstance(inside, str):
            try:
                inside = ast.literal_eval(inside)
            except (ValueError, SyntaxError):
                pass
        content = " | ".join(str(cell) for cell in inside) if isinstance(inside, list) else str(inside)
        pages[row["page"]].append({"type": row.get("type", "text"), "text": content})
    records = [{**meta, "page": page, "page_id": f"{meta['report_id']}:{page}", "rows": rows}
               for page, rows in sorted(pages.items())]
    return records, {"parse_error_lines": errors, "empty_record_lines": empty_records,
                     "pages": len(records), "bytes": len(raw),
                     "sha256": hashlib.sha256(raw).hexdigest()}


def prepare_dataset(reports_per_split=(6, 3, 3), questions_per_split=(100, 50, 50), *,
                    dataset_name="cfqa-v1", exclude_companies=(), questions_per_report=None,
                    one_report_per_company=False):
    destination = ROOT / "data/prepared" / dataset_name
    if (destination / "manifest.json").exists():
        return json.loads((destination / "manifest.json").read_text(encoding="utf-8"))
    archive_path = ROOT / "data/raw/alltxt.zip"
    archive = zipfile.ZipFile(archive_path)
    catalog = {}
    for info in archive.infolist():
        meta = report_metadata(archive_name(info))
        if meta:
            catalog[(meta["stock_code"], meta["year"])] = (info, meta)
    all_pages, queries, selected, rejected = [], [], [], Counter()
    seen_companies = {}
    for split, report_limit, question_limit in zip(
        ("train", "dev", "test"), reports_per_split, questions_per_split, strict=True
    ):
        raw_questions = json.loads(
            (ROOT / f"data/raw/cfqa/split_by_company_{split}.json").read_text(encoding="utf-8")
        )
        groups = defaultdict(list)
        for row in raw_questions:
            years = set(re.findall(r"(?:19|20)\d{2}", row["问题"]))
            if len(years) != 1:
                rejected["question_without_single_explicit_year"] += 1
                continue
            year = years.pop()
            code = str(row["股票代码"]).zfill(6)
            if code in exclude_companies:
                rejected["previously_exposed_company"] += 1
                continue
            if (code, year) not in catalog:
                rejected["report_not_in_finglm_2019_2021"] += 1
                continue
            meta = catalog[(code, year)][1]
            company = re.sub(r"^\*?ST", "", row["公司"], flags=re.I).lower()
            if company not in (meta["company"] + meta["company_full"]).lower():
                rejected["company_code_name_mismatch"] += 1
                continue
            gold_pages = flatten_pages(row["答案出自"])
            if not gold_pages or min(gold_pages) < 1:
                rejected["missing_or_invalid_page_labels"] += 1
                continue
            groups[(code, year)].append(row)
        ordered = sorted(groups, key=lambda item: fingerprint([dataset_name, split, item]))
        split_queries = []
        for key in ordered:
            if sum(item["split"] == split for item in selected) >= report_limit:
                break
            if key[0] in seen_companies and seen_companies[key[0]] != split:
                rejected["company_split_overlap"] += len(groups[key])
                continue
            if one_report_per_company and key[0] in seen_companies:
                continue
            if len(groups[key]) < 5:
                continue
            info, meta = catalog[key]
            local_path = ROOT / "data/raw/reports" / f"{meta['report_id']}.txt"
            local_path.parent.mkdir(parents=True, exist_ok=True)
            if not local_path.exists():
                local_path.write_bytes(archive.read(info))
            pages, audit = parse_report(local_path.read_bytes(), meta)
            if audit["parse_error_lines"] or not pages:
                rejected["report_parse_failure"] += 1
                continue
            available = {page["page"] for page in pages}
            usable = [row for row in groups[key] if set(flatten_pages(row["答案出自"])) <= available]
            if len(usable) < 5:
                rejected["insufficient_questions_with_existing_pages"] += 1
                continue
            usable.sort(key=lambda row: fingerprint([dataset_name, "query", row["id"]]))
            if questions_per_report:
                usable = usable[:questions_per_report]
            seen_companies[key[0]] = split
            all_pages.extend(pages)
            selected.append({**meta, **audit, "split": split, "questions_available": len(usable)})
            for row in usable:
                split_queries.append({
                    "id": f"cfqa-{row['id']}", "split": split,
                    "question": f"{row['公司']}：{row['问题']}", "original_question": row["问题"],
                    "company": row["公司"], "stock_code": key[0], "year": key[1],
                    "answer": row["答案"],
                    "gold_pages": [f"{meta['report_id']}:{page}" for page in flatten_pages(row["答案出自"])],
                    "gold_page_groups": row["答案出自"],
                })
            print(json.dumps({"prepared_report": meta["report_id"], "split": split,
                              "pages": len(pages), "eligible_questions": len(usable)}), flush=True)
        split_queries.sort(key=lambda row: fingerprint(["query-sample-v1", row["id"]]))
        queries.extend(split_queries[:question_limit])
    archive.close()
    write_jsonl(destination / "pages.jsonl", all_pages)
    for split in ("train", "dev", "test"):
        write_jsonl(destination / f"{split}.jsonl", [row for row in queries if row["split"] == split])
    manifest = {
        "dataset": "CFQA company-split subset + FinGLM public annual-report TXT",
        "sources": {"cfqa_sha": "61c9ec3c4335d0411a1735cd228af8b3ead114fc",
                    "finglm_sha": "ff48a9dc5e6c7f9d9a9c6120024dccefd8cbaa80",
                    "zip_url": ZIP_URL, "zip_bytes": archive_path.stat().st_size},
        "reports": selected, "pages": len(all_pages),
        "questions": dict(Counter(row["split"] for row in queries)),
        "exclusions": dict(rejected),
        "selection": {"dataset_name": dataset_name, "excluded_companies": sorted(exclude_companies),
                      "one_report_per_company": one_report_per_company,
                      "questions_per_report": questions_per_report},
        "corpus_hash": fingerprint(all_pages),
        "split_hashes": {split: fingerprint([q for q in queries if q["split"] == split])
                         for split in ("train", "dev", "test")},
        "scope": "Single explicitly named year; supplied company included in query. Original published company splits retained. Raw reports only are indexed; questions and answers are never indexed.",
        "limitations": "Page annotation mapping uses the upstream 1-based PDF-page convention. This TXT subset does not measure OCR or original-PDF table parsing accuracy; page alignment requires sample inspection.",
    }
    write_json(destination / "manifest.json", manifest)
    return manifest
