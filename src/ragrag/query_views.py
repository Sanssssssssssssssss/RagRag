"""Local retrieval views for repeated field lists; the original query remains authoritative."""

import re
from collections import Counter

_CLAUSE = re.compile(r"[^\r\n。！？?!；;]+[\r\n。！？?!；;]*")
_SEPARATOR = re.compile(r"[、,，|]")
_LIST_FIELD = re.compile(r"[\u4e00-\u9fffA-Za-z\s]{2,24}")
_COUNTING = re.compile(r"重复|出现.{0,8}(?:次数|几次|多少次)|(?:统计|计算).{0,8}(?:次数|词频)|顺序")
_PROTECTED = re.compile(r"不要|不能|不得|不可|不应|只看|仅限|必须|要求|排除|除了|是否|多少|如何|什么")
_QUOTING = re.compile(r"[\"'“”‘’「」『』\[\]【】`]|~~~")
_REFERENCE = re.compile(r"分别|[各每这那]|上述|下述|以上|以下|下列|下面|上面|前面|后面|"
                        r"清单|列表|栏目|术语|逐项|次数|多少[回次遍]")
_CONSTRAINT_FIELD = re.compile(r"母公司|合并|口径|人民币|美元|港元|万元|亿元|期初|期末|本期|上期|审计")


def repeated_list_views(question, *, min_repeats=3):
    """Return original, de-duplicated and core views without changing source routing.

    Only exact repeated lists of at least four alphabetic/CJK field names qualify.
    Amounts, dates, sentences, quotations, counting requests and non-repeated
    conditions remain untouched. A core view is additional evidence retrieval,
    not a rewritten user question or an instruction to discard context.
    """
    receipt = {"policy": "repeated-field-views-v2", "applied": False,
               "original": question, "deduplicated": question, "core": question,
               "repeated_spans": [], "min_repeats": min_repeats}
    if (len(question) > 16000 or _COUNTING.search(question) or _QUOTING.search(question)
            or _REFERENCE.search(question)):
        return receipt
    clauses = []
    for match in _CLAUSE.finditer(question):
        body = match[0].strip(" \t\r\n。！？?!；;")
        fields = _SEPARATOR.split(body)
        key = None
        if 4 <= len(fields) <= 40 and all(_LIST_FIELD.fullmatch(field.strip()) for field in fields):
            if _PROTECTED.search(body) or _CONSTRAINT_FIELD.search(body):
                # Avoid removing one list while leaving another dominant,
                # semantically protected list in the purported core question.
                return receipt
            key = "|".join(re.sub(r"\s+", "", field).lower() for field in fields)
        clauses.append((match.start(), match.end(), key))
    counts = Counter(key for _, _, key in clauses if key)
    repeated = {key for key, count in counts.items() if count >= min_repeats}
    if not repeated:
        return receipt
    core_parts, unique_parts, spans, seen = [], [], [], set()
    previous = 0
    for start, end, key in clauses:
        core_parts.append(question[previous:start])
        unique_parts.append(question[previous:start])
        if key in repeated:
            spans.append({"start": start, "end": end, "occurrences": counts[key]})
            if key not in seen:
                unique_parts.append(question[start:end])
            seen.add(key)
        else:
            core_parts.append(question[start:end])
            unique_parts.append(question[start:end])
        previous = end
    core_parts.append(question[previous:])
    unique_parts.append(question[previous:])
    core = "".join(core_parts).strip()
    if len(core) < 8:
        return receipt
    return {**receipt, "applied": True, "core": core,
            "deduplicated": "".join(unique_parts).strip(), "repeated_spans": spans}
