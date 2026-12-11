"""Report identity aliases supported by source rows, and conservative scope selection."""

import re
from collections import defaultdict

from ragrag.company_suggestions import (
    identity_text,
    negated_subject,
    replace_unquoted_identity,
    subject_probe,
    suggest_companies,
)

_LABEL = re.compile(r"^(?:公司的?中文(?:名称|简称)|公司简称|股票简称|证券简称)$")
_GENERIC = {"公司", "本公司", "集团", "本集团", "报告", "本报告", "发行人", "上市公司",
            "股份公司", "有限公司", "股份有限公司", "不适用", "无", "无变更", "母公司", "本企业",
            "我公司", "本行", "该行", "公司类型", "股权取得方式", "报告期内取得和处置子公司方式",
            "业务性质", "股权处置方式", "最初投资成本", "注册资本", "主要业务", "经营范围", "主营业务",
            "主要产品或服务", "营业收入", "注册地", "总资产", "所处行业", "主要产品", "投资成本",
            "A股", "B股", "H股", "我们", "我司", "未变更", "最初投资金额（元）",
            "注册资本（万元）", "全行", "我行", "公司本部", "本部", "未发生变更"}
_SELF_PRONOUN = re.compile(r"^(?:(?:本公司|公司|本企业|企业|本集团|集团|母公司|本行|我公司|股份公司|发行人)"
                           r"(?:或|和|及|与)?)+$")
_COVER = re.compile(r"(?:公司|证券|股票)简称\s*[:：]\s*([*＊]?(?:ST)?[\u4e00-\u9fffA-Za-z0-9]{2,30})")
ALIAS_POLICY_VERSION = "source-aliases-v6"
SCOPE_POLICY_VERSION = "explicit-report-title-complete-confirmable-identity-v7"
_QUERY_CHARACTERS = {code: code - 65248 for code in range(0xFF01, 0xFF5F)}
_QUERY_CHARACTERS.update({0x3000: " ", 0x200B: None, 0x200C: None, 0x200D: None, 0xFEFF: None})


def normalize_query(text):
    """Fold fullwidth ASCII and invisible separators without rewriting terms or numbers."""
    return text.translate(_QUERY_CHARACTERS)


def normalized_alias(text):
    return re.sub(r"^[*＊]?st", "", re.sub(r"\s+", "", text).lower())


def trim_identity_labels(value):
    return re.split(r"公司[ABH]股代码|[ABH]股代码|公司代码|股票代码|证券代码|"
                    r"债券代码|债券简称|公告编号", value, maxsplit=1)[0]


def distinctive_alias(value):
    compact = re.sub(r"\s+", "", value)
    normalized = normalized_alias(compact)
    return (compact not in _GENERIC and 2 <= len(normalized) <= 60 and not normalized.isdigit()
            and not _SELF_PRONOUN.fullmatch(re.sub(r"[()（）]", "", compact))
            and bool(re.fullmatch(r"[*＊\u4e00-\u9fffA-Za-z0-9（）()&·.]+", compact)))


def source_aliases(pages, metadata, max_page=20):
    """Extract identities from labelled front matter; do not infer aliases from QA data."""
    result = {}
    full_name = normalized_alias(metadata["company_full"])

    def add(value, page, index, method):
        value = value.strip(" \t,，、;；:：\"'“”")
        normalized = normalized_alias(value)
        if not distinctive_alias(value):
            return
        key = (normalized, page["page_id"], index)
        result[key] = {"alias": value, "page_id": page["page_id"], "row_index": index,
                       "raw_text": page["rows"][index]["text"], "method": method}

    for page in pages:
        if page["page"] > max_page:
            continue
        own_code = re.compile(rf"(?<!\d){re.escape(metadata['stock_code'])}(?!\d)")
        code_on_page = any(own_code.search(row["text"]) for row in page["rows"])
        header = None
        for index, row in enumerate(page["rows"]):
            text = row["text"]
            anchored_cover = (len(text) < 120 and (own_code.search(text) or
                              (page["page"] <= 3 and code_on_page and
                               re.match(r"^(?:公司|证券|股票)简称\s*[:：]", text))))
            if anchored_cover:
                for match in _COVER.finditer(text):
                    name = trim_identity_labels(match.group(1))
                    add(name, page, index, "labelled_short_name")
            cells = [cell.strip() for cell in text.split("|")]
            if row["type"] != "excel":
                header = None
                continue
            for column, cell in enumerate(cells[:-1]):
                pair_layout = sum(bool(cell) for cell in cells) <= 2 or own_code.search(text)
                own_identity = cell not in {"股票简称", "证券简称"} or code_on_page
                if (pair_layout and own_identity and _LABEL.fullmatch(cell) and cells[column + 1]
                        and not _LABEL.fullmatch(cells[column + 1])):
                    # A label/value pair is different from a multi-column header.
                    if not re.search(r"代码|交易所|变更|种类|名称|简称", cells[column + 1]):
                        add(cells[column + 1], page, index, "label_value")
            definition = [cell for cell in cells if cell]
            if (len(definition) == 3 and definition[1] in {"指", "系"}
                    and normalized_alias(definition[2]) == full_name):
                for alias in re.split(r"[、,，/]", definition[0]):
                    add(alias, page, index, "self_definition")
            if header and len(cells) == len(header) and metadata["stock_code"] in cells:
                for column, cell in enumerate(header):
                    if cell in {"股票简称", "证券简称", "变更前股票简称"}:
                        add(cells[column], page, index, "stock_identity_table")
            if any(cell in {"股票代码", "证券代码"} for cell in cells):
                header = cells
            elif header:
                header = None
    return list(result.values())


class ReportScope:
    def __init__(self, reports, aliases=None):
        self.reports = reports
        self.by_year = defaultdict(lambda: defaultdict(set))
        self.by_identity = defaultdict(set)
        for report_id, metadata in reports.items():
            names = [metadata["company"], metadata["company_full"], metadata["stock_code"]]
            canonical = {normalized_alias(name) for name in names}
            # Two-character self-definitions such as "基础" are valid names in
            # their own report, but also common industry words in other queries.
            names.extend(row["alias"] for row in (aliases or {}).get(report_id, [])
                         if len(normalized_alias(row["alias"])) >= 3
                         or normalized_alias(row["alias"]) in canonical)
            for name in names:
                alias = normalized_alias(name)
                if alias and (alias == metadata["stock_code"] or distinctive_alias(name)):
                    self.by_year[metadata["year"]][alias].add(report_id)
                    self.by_identity[alias].add(metadata["stock_code"])

    def resolve(self, question):
        question = normalize_query(question)
        years = set(re.findall(r"(?<!\d)(?:19|20)\d{2}(?!\d)", question))
        trace = {"years": sorted(years), "report_id": "", "matched_aliases": {},
                 "policy": SCOPE_POLICY_VERSION}
        selected_years = years
        reports = list(re.finditer(r"(?<!\d)((?:19|20)\d{2})年?(?:年度报告|年报)", question))
        report_years = {match[1] for match in reports}
        if len(report_years) == 1:
            report_year = next(iter(report_years))
            preceding_years = set(re.findall(r"(?<!\d)(?:19|20)\d{2}(?!\d)", question[:reports[0].end()]))
            if preceding_years <= {report_year}:
                selected_years = {report_year}
                trace["year_selection"] = "explicit_report_title"
        if len(selected_years) != 1:
            return {**trace, "status": "one_explicit_year_required"}
        year = next(iter(selected_years))
        trace["report_year"] = year
        if negated_subject(question):
            return {**trace, "status": "negated_company_requires_explicit_scope"}
        unquoted = identity_text(question, self.by_year.get(year, {}))
        normalized = re.sub(r"\s+", "", unquoted).lower()
        stock_codes = set(re.findall(r"(?<!\d)\d{6}(?!\d)", unquoted))
        matched = defaultdict(list)
        for alias, report_ids in self.by_year.get(year, {}).items():
            present = alias in stock_codes if alias.isdigit() else alias in normalized
            if present:
                for report_id in report_ids:
                    matched[report_id].append(alias)
        trace["matched_aliases"] = dict(matched)
        identities = set()
        for alias, codes in self.by_identity.items():
            present = alias in stock_codes if alias.isdigit() else alias in normalized
            if present:
                identities.update(codes)
        trace["mentioned_company_codes"] = sorted(identities)
        comparison = re.search(r"对比|比较|相比|分别|各自|哪[一家个]|两家|两公司", question)
        leading = re.split(r"(?<!\d)(?:19|20)\d{2}", unquoted, maxsplit=1)[0]
        # Only the adjacent subject clause can express a multi-company scope.
        # Earlier pasted fields often contain enumeration punctuation.
        leading = re.sub(r"\s+", "", re.split(r"[;；。\n\r]", leading)[-1]).lower()
        joined_names = re.split(r"以及|和|与|及|、", leading.strip(":"))
        if (leading.strip(":") not in self.by_year.get(year, {}) and len(joined_names) > 1
                and all(len(name) >= 2 for name in joined_names)
                and (comparison or any(name in self.by_identity for name in joined_names))):
            return {**trace, "status": "multiple_companies_require_explicit_scope"}
        if len(identities) > 1 and comparison:
            return {**trace, "status": "multiple_companies_require_explicit_scope"}
        exact_candidates = suggest_companies(question, self.by_year.get(year, {}), self.reports,
                                             exact_only=True)
        if len(exact_candidates) > 1:
            return {**trace, "status": "company_confirmation_required", "company_candidates": exact_candidates,
                    "candidate_count": len(exact_candidates), "candidate_set_complete": True}
        probe = subject_probe(question)
        if exact_candidates and len(identities) <= 1:
            return {**trace, "report_id": exact_candidates[0]["report_id"], "status": "explicit_subject_identity"}
        if probe and not exact_candidates:
            predicate_matches = set()
            for alias, report_ids in self.by_year.get(year, {}).items():
                if (not alias.isdigit() and probe.lower().startswith(alias)
                        and re.match(r"(?:公司)?(?:的|在|知道|是否|有无|有没有|披露|公布|发布|截至)",
                                     probe.lower()[len(alias):])):
                    predicate_matches.update(report_ids)
            if len(predicate_matches) == 1 and len(identities) == 1:
                return {**trace, "report_id": next(iter(predicate_matches)), "status": "explicit_subject_predicate"}
            suggestions = suggest_companies(question, self.by_year.get(year, {}), self.reports)
            if suggestions:
                return {**trace, "status": "company_confirmation_required", "company_candidates": suggestions,
                        "candidate_count": len(suggestions), "candidate_set_complete": True}
            # An explicit unknown name must not become another company merely
            # because that company's shorter alias appears inside the name.
            return {**trace, "status": "company_missing_or_ambiguous"}
        if len(matched) == 1 and len(identities) == 1:
            return {**trace, "report_id": next(iter(matched)), "status": "unique_company"}
        if len(reports) == 1:
            # A company-named report is an explicit document selection. Company
            # names inside a quoted row label need not be additional report selectors.
            title_company = normalized_alias(subject_probe(question)
                                              or question[:reports[0].start()].strip(" ：:"))
            anchored = self.by_year.get(year, {}).get(title_company, set())
            if len(anchored) == 1:
                return {**trace, "report_id": next(iter(anchored)), "status": "explicit_report_title"}
        prefix = re.split(r"[:：]", question, maxsplit=1)
        if len(prefix) == 2:
            anchor = normalized_alias(prefix[0])
            anchored = self.by_year.get(year, {}).get(anchor, set())
            comparison = re.search(r"对比|比较|分别|各自|哪[一家个]|两家|两公司", prefix[1])
            if len(anchored) == 1 and not comparison:
                return {**trace, "report_id": next(iter(anchored)), "status": "explicit_subject_prefix"}
        if not matched and not identities:
            suggestions = suggest_companies(question, self.by_year.get(year, {}), self.reports)
            if suggestions:
                return {**trace, "status": "company_confirmation_required", "company_candidates": suggestions,
                        "candidate_count": len(suggestions), "candidate_set_complete": True}
        return {**trace, "status": "company_missing_or_ambiguous"}

    def confirm(self, question, report_id):
        trace = self.resolve(question)
        if trace["status"] != "company_confirmation_required":
            raise ValueError("This question has no pending company suggestion")
        candidate = next((c for c in trace["company_candidates"] if c["report_id"] == report_id), None)
        if candidate is None:
            raise ValueError("The selected report is not a candidate for this question and year")
        corrected = replace_unquoted_identity(normalize_query(question), candidate["input_name"],
                                              candidate["company"])
        return {**trace, "report_id": report_id, "status": "user_confirmed_company",
                "confirmed_candidate": candidate, "corrected_question": corrected}
