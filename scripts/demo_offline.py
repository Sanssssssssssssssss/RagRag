"""Run real archive retrieval against two small fictional reports."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import offline_network

offline_network.block_network()

from ragrag import retrieval  # noqa: E402
from ragrag.archive import ArchiveRetriever, ReportArchive  # noqa: E402
from ragrag.artifacts import write_json  # noqa: E402


def main():
    with TemporaryDirectory(prefix="ragrag-demo-") as temporary:
        root = Path(temporary)
        archive_path = root / "reports.zip"
        aliases_path = root / "aliases.json"
        retrieval.ROOT = root
        with ZipFile(archive_path, "w") as archive:
            for code, company, revenue in [("990001", "澄川装备", "1200"), ("990002", "云岚电力", "2300")]:
                name = f"2025-03-01__{company}股份有限公司__{code}__{company}__2024年__年度报告.txt"
                rows = [
                    {"page": 1, "type": "text", "inside": f"{company} 2024 年年度报告"},
                    {"page": 2, "type": "text", "inside": "财务摘要，单位：万元"},
                    {"page": 2, "type": "excel", "inside": ["项目", "本期金额", "上期金额"]},
                    {"page": 2, "type": "excel", "inside": ["营业收入", revenue, "1000"]},
                ]
                archive.writestr(name, "\n".join(json.dumps(row, ensure_ascii=False) for row in rows))
        archive = ReportArchive(archive_path)
        try:
            aliases = {}
            for report, metadata in archive.reports.items():
                _, audit = archive.read(report)
                aliases[report] = {"source_sha256": audit["sha256"], "aliases": [{"alias": metadata["company"]}]}
            write_json(aliases_path, {"archive_identity": archive.catalog_identity, "reports": aliases})
        finally:
            archive.close()

        retriever = ArchiveRetriever(archive_path, aliases_path=aliases_path, candidate={"rerank": False},
                                     edge_policy="facts")
        try:
            pages = retriever.search("澄川装备2024年营业收入是多少？")
            exact = {"status": retriever.last_trace["status"], "report_id": retriever.last_trace["report_id"],
                     "page": pages[0].meta["page_id"]}
            assert exact == {"status": "ok", "report_id": "990001-2024", "page": "990001-2024:2"}

            typo = "澄川装贝2024年营业收入是多少？"
            assert not retriever.search(typo)
            trace = retriever.last_trace
            candidate_ids = [row["report_id"] for row in trace["scope"]["company_candidates"]]
            assert candidate_ids == ["990001-2024"]
            pending = {"status": trace["scope"]["status"], "candidates": candidate_ids}
            resolved = retriever.search(typo, confirmed_report_id="990001-2024")
            assert resolved[0].meta["page_id"] == exact["page"]

            assert not retriever.search("澄川装备和云岚电力2024年营业收入分别是多少？")
            assert offline_network.ATTEMPTS == 0
            print(json.dumps({"exact": exact, "typo": pending, "confirmed_page": exact["page"],
                              "ambiguous": retriever.last_trace["status"], "network_attempts": 0},
                             ensure_ascii=False, indent=2))
        finally:
            retriever.close()


if __name__ == "__main__":
    main()
