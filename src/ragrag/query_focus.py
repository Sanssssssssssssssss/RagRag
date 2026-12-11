"""Exclude only explicitly discarded, repeated field lists; retain ambiguous prose."""

import re

_HEADERS = re.compile(r"(?:^|(?<=[。！？?!\n]))(?P<header>[^。！？?!\n:：]{1,90})[:：]")
# A positive grammar deliberately declines negation, exceptions, and instructions
# to ignore only part of a section. Arbitrary natural language is not a safe cut.
_SECTION = (r"(?:以下|下面|下方|后面|后附|附带|末尾)(?:的|是)?"
            r"(?:误贴|误粘贴|附带|辅助)?(?:的)?"
            r"(?:文字|内容|备注|记录|背景|模板(?:字段|条目)?|字段|信息|材料)")
_EXPLICIT_HEADER = re.compile(
    rf"(?:(?:请)?忽略\s*{_SECTION}|{_SECTION}\s*[,，]?\s*"
    r"(?:请)?(?:忽略|不参与(?:检索|查询)|无需考虑|不必考虑))")
_REFERENTIAL = re.compile(
    r"以下|下[面方文]|后[附面文]|附[带录件]|这(?:段|些|条)|上述|原文|引文|引用|片段|"
    r"OCR|重复|出现.*次", re.I)
_QUOTED = re.compile(
    r'“[^”]*(?:”|$)|‘[^’]*(?:’|$)|「[^」]*(?:」|$)|【[^】]*(?:】|$)|'
    r'"[^"]*(?:"|$)|\x27[^\x27]*(?:\x27|$)', re.S)
_FIELD = re.compile(r"[\u4e00-\u9fffA-Za-z][\u4e00-\u9fffA-Za-z \t]{0,31}")


def _inside_fence(text):
    active = None
    for line in text.splitlines():
        match = re.match(r"^\s*(`{3,}|~{3,})", line)
        if not match:
            continue
        fence = match[1]
        if active is None:
            active = fence
        elif fence[0] == active[0] and len(fence) >= len(active):
            active = None
    return active is not None


def _repeated_fields(tail):
    """Require an entire repeated list, so a trailing new sentence cannot disappear."""
    fields = [part.strip() for part in re.split(r"[、，,；;\n]+", tail.strip()) if part.strip()]
    if len(fields) < 2 or any(not _FIELD.fullmatch(part) for part in fields):
        return False
    # The 64-field ceiling bounds work and intentionally declines complex inputs.
    return any(len(fields) % period == 0
               and all(field == fields[index % period] for index, field in enumerate(fields))
               for period in range(1, min(64, len(fields) // 2) + 1))


def focus_query(question):
    receipt = {"policy": "explicit-repeated-fields-v2", "changed": False, "excluded_spans": []}
    quotes = [m.span() for m in _QUOTED.finditer(question)]
    for match in _HEADERS.finditer(question):
        if not _EXPLICIT_HEADER.fullmatch(match["header"].strip()):
            continue
        if any(left <= match.start() < right for left, right in quotes):
            continue
        if _inside_fence(question[:match.start()]):
            continue
        primary = question[:match.start()].rstrip(" \t\n。")
        tail = question[match.end():]
        if len(primary) < 8 or _REFERENTIAL.search(primary) or not _repeated_fields(tail):
            continue
        return primary, {**receipt, "changed": True, "original_question": question,
                         "effective_question": primary,
                         "excluded_spans": [{"start": match.start(), "end": len(question),
                                             "reason": "explicit_user_exclusion"}]}
    return question, receipt
