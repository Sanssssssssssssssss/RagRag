"""Render, OCR and package isolated full scans or flagged pages of native PDFs."""

import argparse
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from ragrag.artifacts import write_json
from ragrag.settings import ROOT


def run(args):
    output = ROOT / args.output
    output.mkdir(parents=True, exist_ok=False)
    source_runtime = Path(__file__).resolve().parents[1]
    if not (source_runtime / "runtime.json").is_file():
        raise ValueError("Run this batch through run_frozen.py")
    if args.native and args.full_scan_receipts:
        raise ValueError("Choose native low-text pages or explicit full-scan PDF receipts")
    if args.full_scan_receipts:
        receipts = [ROOT / path for path in args.full_scan_receipts]
    elif args.native:
        receipts = sorted(path for directory in args.source_dirs
                          for path in (ROOT / directory).glob("*/receipt.json"))
    else:
        receipts = sorted((ROOT / args.originals).glob("*/receipt.json"))
        receipts.append(ROOT / args.hongyu / "receipt.json")
    sources = [json.loads(path.read_text(encoding="utf-8")) for path in receipts]
    if args.native:
        prepared = {path.parent.name for path in (ROOT / args.native).glob("*/manifest.json")}
        if len(sources) != len(prepared) or {row["report_id"] for row in sources} != prepared:
            raise ValueError("Native prepared reports and source PDF inventory differ")
    elif args.full_scan_receipts:
        if not sources or len({row["report_id"] for row in sources}) != len(sources):
            raise ValueError("Explicit full-scan sources must have distinct report identities")
    elif len(sources) != 7 or len({row["report_id"] for row in sources}) != 7:
        raise ValueError("Expected seven distinct previously checked original PDFs")
    write_json(output / "commitment.json", {
        "sources": sources, "workers": args.workers, "dpi": 300, "det_limit_side_len": 4096,
        "source_runtime": str(source_runtime.relative_to(ROOT)), "layout": "coordinates", "native": args.native,
        "boundary": "Source PDFs are bound by issuer/year and hashes. Native mode OCRs only declared low-text pages; "
                    "scan mode recognizes full PDFs. OCR completion is not factual accuracy or verified table alignment.",
    })

    def process(receipt_path):
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        report_id = receipt["report_id"]
        directory = output / report_id
        directory.mkdir()
        result = {"report_id": report_id, "stages": []}

        def stage(name, python, script, arguments):
            print(json.dumps({"report_id": report_id, "stage": name, "status": "started"}), flush=True)
            command = [
                str(ROOT / python), "-u", str(ROOT / "scripts/run_frozen.py"),
                "--runtime", str((directory / f"runtime-{name}").relative_to(ROOT)),
                "--source-runtime", str(source_runtime.relative_to(ROOT)), f"scripts/{script}", *arguments,
            ]
            with (directory / f"{name}.log").open("w", encoding="utf-8") as log:
                completed = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                           timeout=14400, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            result["stages"].append({"stage": name, "exit_code": completed.returncode})
            write_json(directory / "progress.json", result)
            if completed.returncode:
                raise RuntimeError(f"{name} failed; see retained stage log")

        try:
            selected_pages = None
            native_directory = ROOT / args.native / report_id if args.native else None
            if native_directory:
                native_manifest = json.loads((native_directory / "manifest.json").read_text(encoding="utf-8"))
                if native_manifest["source_pdf"]["sha256"] != receipt["sha256"]:
                    raise ValueError("Native extraction and rendered PDF source differ")
                selected_pages = native_manifest["pages_requiring_ocr"]
                if not selected_pages:
                    result.update(manifest=str((native_directory / "manifest.json").relative_to(ROOT)),
                                  quality={"pages": receipt["pages"], "ocr_pages": 0}, status="already_native_complete")
                    write_json(directory / "summary.json", result)
                    return result
            stage("render", ".venv/Scripts/python.exe", "render_pdf_pages.py", [
                "--pdf", str((receipt_path.parent / "original.pdf").relative_to(ROOT)),
                "--output", str((directory / "images").relative_to(ROOT)), "--dpi", "300",
                *(["--pages", *map(str, selected_pages)] if selected_pages else [])])
            stage("ocr", ".venv-ocr/Scripts/python.exe", "benchmark_rapidocr.py", [
                "--images", str((directory / "images").relative_to(ROOT)),
                "--output", str((directory / "ocr").relative_to(ROOT)), "--det-sizes", "4096",
                "--limit-type", "max"])
            if native_directory:
                stage("overlay", ".venv/Scripts/python.exe", "merge_pdf_ocr_overlay.py", [
                    "--native", str(native_directory.relative_to(ROOT)),
                    "--ocr", str((directory / "ocr").relative_to(ROOT)),
                    "--output", str((directory / "overlay").relative_to(ROOT))])
            else:
                stage("overlay", ".venv/Scripts/python.exe", "prepare_ocr_overlay.py", [
                    "--output", str((directory / "overlay").relative_to(ROOT)),
                    "--ocr", str((directory / "ocr").relative_to(ROOT)), "--variant", "det4096",
                    "--pdf-receipt", str(receipt_path.relative_to(ROOT)), "--layout", "coordinates"])
            result["quality"] = json.loads((directory / "overlay/quality.json").read_text(encoding="utf-8"))
            result["manifest"] = str((directory / "overlay/manifest.json").relative_to(ROOT))
        except Exception as error:
            result.update(error=type(error).__name__, message=str(error))
        write_json(directory / "summary.json", result)
        print(json.dumps({"report_id": report_id, "status": "error" if "error" in result else "complete"}), flush=True)
        return result

    results = []
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        for future in as_completed([executor.submit(process, path) for path in receipts]):
            results.append(future.result())
            write_json(output / "progress.json", results)
    write_json(output / "summary.json", {
        "reports": results, "errors": sum("error" in row for row in results),
        "pages": sum(row.get("quality", {}).get("pages", 0) for row in results),
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument("--originals", default="runs/longrun-20261021/recovered-original-pdfs-v1")
    parser.add_argument("--hongyu", default="runs/longrun-20261021/recovered-hongyu-original-v1")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--native", help="Prepared native overlay directory; OCR only each report's flagged pages")
    parser.add_argument("--source-dirs", nargs="*", default=[])
    parser.add_argument("--full-scan-receipts", nargs="+",
                        help="Explicit original-PDF receipts requiring full OCR, including broken text mappings")
    run(parser.parse_args())
