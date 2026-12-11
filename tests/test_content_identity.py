import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from audit_content_duplicates import page_identity  # noqa: E402


def digest(rows):
    page = {"report_id": "123456-2021", "rows": rows, "company": "示例"}
    return page_identity(page, Counter(), 1)[0]


def test_amount_sign_blank_column_and_source_unit_are_not_duplicate_noise():
    base = [{"type": "页眉", "text": "单位：元"}, {"type": "excel", "text": "收入 | -100 | "}]
    candidates = [
        [{"type": "页眉", "text": "单位：万元"}, base[1]],
        [base[0], {"type": "excel", "text": "收入 | 100 | "}],
        [base[0], {"type": "excel", "text": "收入 | -100 | 0"}],
        [base[0], {"type": "excel", "text": "收入 | | -100"}],
    ]
    assert all(digest(candidate) != digest(base) for candidate in candidates)
    assert digest(base + [{"type": "页脚", "text": "年度报告"}]) == digest(base)
