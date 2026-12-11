"""Explicit monetary scales and currencies; no exchange-rate inference."""

import re
from decimal import Decimal

from ragrag.cleaning import normalize

SCALES = {name: Decimal(value) for name, value in
          (("元", 1), ("千元", 1000), ("万元", 10000),
           ("百万元", 1000000), ("亿元", 100000000))}
_CURRENCY_NAMES = {
    "人民币": "CNY", "CNY": "CNY", "RMB": "CNY",
    "美元": "USD", "美金": "USD", "USD": "USD",
    "港元": "HKD", "港币": "HKD", "HKD": "HKD",
    "日元": "JPY", "日币": "JPY", "JPY": "JPY",
    "欧元": "EUR", "EUR": "EUR",
}
_CURRENCY_PATTERN = "|".join(_CURRENCY_NAMES)
_SCALE_PATTERN = "|".join(sorted(SCALES, key=len, reverse=True))
_MONEY = re.compile(
    rf"^(?:(?P<currency>{_CURRENCY_PATTERN})\s*)?"
    rf"(?P<scale>{_SCALE_PATTERN})?$", re.IGNORECASE)
_UNIT_FIELD = re.compile(r"单位\s*[:：]\s*([^;；,，()（）]+)")
_PARENS = re.compile(r"[(（]([^()（）]{1,24})[)）]")
_CURRENCY_FIELD = re.compile(r"币种\s*[:：]\s*([^;；,，()（）\s]+)")


def monetary_metadata(text):
    """Return explicit units and currencies, plus unsupported currency fields."""
    text = normalize(text)
    scales, currencies, unknown = set(), set(), set()
    expressions = [match[1].split("币种")[0].strip() for match in _UNIT_FIELD.finditer(text)]
    expressions.extend(match[1].strip() for match in _PARENS.finditer(text))
    # A bare, complete monetary label is allowed; arbitrary prose is not.
    expressions.append(text)
    for expression in expressions:
        match = _MONEY.fullmatch(expression)
        if not match or not (match["currency"] or match["scale"]):
            continue
        currency = match["currency"]
        if currency:
            currencies.add(_CURRENCY_NAMES[currency.upper() if currency.isascii() else currency])
        # "单位：美元" denotes base dollars; a bare "人民币" is only a currency.
        if match["scale"]:
            scales.add(match["scale"])
        elif currency in {"美元", "美金", "港元", "日元", "欧元"}:
            scales.add("元")
    for match in _CURRENCY_FIELD.finditer(text):
        label = match[1]
        key = label.upper() if label.isascii() else label
        if key in _CURRENCY_NAMES:
            currencies.add(_CURRENCY_NAMES[key])
        else:
            unknown.add(label)
    return scales, currencies, unknown


def is_monetary_label(text):
    """Recognize a complete short label, including scan-page currency headings."""
    value = normalize(text)
    if len(value) > 80:
        return False
    if _UNIT_FIELD.search(value) or _CURRENCY_FIELD.search(value):
        return True
    match = _MONEY.fullmatch(value)
    return bool(match and match["currency"] and match["scale"])
