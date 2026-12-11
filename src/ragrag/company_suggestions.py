"""Source-bound spelling candidates; suggestions never select a report automatically."""

import re

from ragrag.query_focus import _repeated_fields

_QUOTED = re.compile(r'```[\s\S]*?(?:```|$)|“[^”]*(?:”|$)|‘[^’]*(?:’|$)|"[^"\n]*(?:"|$)|\'[^\'\n]*(?:\'|$)')
_NEGATED_SUBJECT = re.compile(r"不要|不是|并非|而非|别查|不查|不看|无需查|不用查|忽略|排除|除外|除去")
_NON_SUBJECT = {"公司", "企业", "集团", "年报", "收入", "利润", "资产", "财务", "报告",
                "股价", "金额", "数据", "指标", "这家", "那个", "我们", "我司", "本行"}
_REFERENCE_TAIL = re.compile(
    r"(?:附带|以下|后附|下面)(?:案例|例子|样例|示例|模板)[^:：\n]{0,12}"
    r"(?:仅供|仅作)[^:：\n]{0,8}(?:参考|格式|演示)[:：]")
_REFERENCE_FIELDS = {"采购", "现金流", "税费", "收入", "营业收入", "利润", "净利润", "研发",
                     "财务报表", "贷款", "供应商", "员工", "风险", "治理", "合同", "子公司"}


def identity_text(question, known_aliases=()):
    """Quoted examples and code are evidence text, not company selectors."""
    text = _QUOTED.sub(lambda match: " " * len(match[0]), question)
    reference = _REFERENCE_TAIL.search(text)
    if reference:
        tail = text[reference.end():]
        fields = [part.strip().lower() for part in re.split(r"[、，,；;\n]+", tail) if part.strip()]
        # A small positive grammar: source names and ordinary field labels only.
        # Unknown prose or even repeated new instructions remain scope evidence.
        if _repeated_fields(tail) and all(field in known_aliases or field in _REFERENCE_FIELDS for field in fields):
            text = text[:reference.start()] + " " * (len(text)-reference.start())
    return text


def negated_subject(question):
    leading = re.split(r"(?<!\d)(?:19|20)\d{2}", question, maxsplit=1)[0]
    return bool(_NEGATED_SUBJECT.search(leading))


def replace_unquoted_identity(question, input_name, company):
    pattern = re.compile(r"\s*".join(re.escape(char) for char in input_name), re.I)
    pieces, cursor = [], 0
    for match in _QUOTED.finditer(question):
        pieces.extend([pattern.sub(lambda _: company, question[cursor:match.start()]), match[0]])
        cursor = match.end()
    pieces.append(pattern.sub(lambda _: company, question[cursor:]))
    return "".join(pieces)


def one_edit_apart(left, right):
    if left == right or abs(len(left)-len(right)) > 1:
        return False
    if len(left) == len(right):
        differences = [i for i, (a, b) in enumerate(zip(left, right, strict=True)) if a != b]
        return len(differences) == 1 or (len(differences) == 2
            and differences[1] == differences[0]+1
            and left[differences[0]] == right[differences[1]]
            and left[differences[1]] == right[differences[0]])
    short, long = (left, right) if len(left) < len(right) else (right, left)
    i = 0
    while i < len(short) and short[i] == long[i]:
        i += 1
    return short[i:] == long[i+1:]


def subject_probe(question):
    """Only an explicit leading subject, never an arbitrary near match in body text."""
    if negated_subject(question):
        return ""
    # A quoted name is not accepted as a leading selection. Masking only after
    # extraction could accidentally promote another name later in the query.
    subject = re.split(r"[:：]|(?<!\d)(?:19|20)\d{2}", question, maxsplit=1)[0].strip()
    subject = re.sub(r"^(?:麻烦|请)?(?:帮我)?(?:查一下|查下|查查|查询|查看|检索|看看|请问|查)[，, ]*", "", subject)
    subject = re.sub(r"\s+", "", subject)
    if not 2 <= len(subject) <= 24 or not re.fullmatch(r"[\u4e00-\u9fffA-Za-z]+", subject):
        return ""
    if subject in _NON_SUBJECT:
        return ""
    if re.search(r"对比|比较|相比|分别|哪家|本公司|这家|那个|我们", subject):
        return ""
    return subject


def suggest_companies(question, year_aliases, reports, *, exact_only=False):
    """Return all equally eligible source candidates; ordering is not confidence.

    A two-character probe may only recover a missing character in a three-
    character alias. Two-character substitutions are too weak. Exact aliases
    can be offered separately when the source catalogue itself is ambiguous.
    """
    probe = subject_probe(question)
    if not probe:
        return []
    probes = [probe]
    if probe.endswith("公司") and len(probe) >= 5:
        probes.append(probe[:-2])
    matches = {}
    for input_name in probes:
        aliases = [(input_name.lower(), year_aliases.get(input_name.lower(), ()))] if exact_only else year_aliases.items()
        for alias, ids in aliases:
            exact = input_name.lower() == alias
            eligible = exact if exact_only else (
                len(alias) >= 3 and one_edit_apart(input_name.lower(), alias)
                and (len(input_name) != 2 or len(alias) == 3))
            if alias.isdigit() or not eligible:
                continue
            for rid in ids:
                meta = reports[rid]
                candidate = {"report_id": rid, "company": meta["company"], "stock_code": meta["stock_code"],
                             "year": meta["year"], "matched_alias": alias, "input_name": input_name,
                             "edit_distance": 0 if exact else 1, "requires_confirmation": True,
                             "match_method": "source_alias_exact" if exact else "source_alias_one_edit"}
                previous = matches.get(rid)
                rank = (-len(input_name), abs(len(input_name)-len(alias)), alias)
                previous_rank = ((-len(previous["input_name"]),
                                  abs(len(previous["input_name"])-len(previous["matched_alias"])),
                                  previous["matched_alias"]) if previous else None)
                if previous is None or rank < previous_rank:
                    matches[rid] = candidate
    return sorted(matches.values(), key=lambda r: (r["company"], r["stock_code"], r["report_id"]))


def company_clarification(trace):
    scope = trace.get("scope", {})
    if scope.get("status") != "company_confirmation_required":
        return None
    candidates = scope.get("company_candidates", [])
    if not candidates:
        return None
    preview = candidates[:5]
    choices = "、".join(f"{c['company']}（{c['stock_code']}，{c['year']}年）" for c in preview)
    reason = "公司名称对应多个报告。" if all(c["edit_distance"] == 0 for c in candidates) else "公司名称可能有漏字或错字。"
    if len(candidates) > len(preview):
        answer = (f"{reason}共{len(candidates)}个来源候选，先列出：{choices}。"
                  "请提供股票代码缩小范围，或从完整候选列表确认；排列顺序不表示可信度。")
    else:
        answer = f"{reason}你指的是{choices}吗？请确认后继续。"
    return {"answer": answer,
            "status": "company_confirmation_required", "abstain": True, "citations": [],
            "company_candidates": candidates, "candidate_count": len(candidates),
            "candidate_order": "company_then_stock_code_not_confidence", "retrieval": trace, "usage": {}}
