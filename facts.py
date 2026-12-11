"""Small, inspectable English vocabulary and quantity comparisons for policy text."""

import calendar
import re
from dataclasses import dataclass
from datetime import date
from decimal import Decimal


_SMALL = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()
_TENS = "twenty thirty forty fifty sixty seventy eighty ninety".split()
_WORDS = {word: index for index, word in enumerate(_SMALL)}
_WORDS.update(dict(zip(_TENS, range(20, 100, 10))))
_WORD_NUMBER = rf"(?:(?:{'|'.join(_TENS)})(?:[- ](?:{'|'.join(_SMALL[1:10])}))?|{'|'.join(_SMALL)})"
_NUMBER = rf"(?:\d{{1,3}}(?:,\d{{3}})+(?:\.\d+)?|\d+(?:\.\d+)?|\.\d+|{_WORD_NUMBER})"
_CURRENCY = r"(?:USD|EUR|GBP|INR|[$€£₹])"
_UNIT = r"(?:business\s+days?|working\s+days?|calendar\s+days?|days?|weeks?|hours?|minutes?|months?|years?|percent(?:age)?|per\s+cent|%|dollars?|euros?|pounds?|rupees?|USD|EUR|GBP|INR)"
_MONTHS = {name.lower(): i for i in range(1, 13) for name in (calendar.month_name[i], calendar.month_abbr[i])}
_MONTH = "(?:" + "|".join(sorted(_MONTHS, key=len, reverse=True)) + r")\.?"
_DAY = r"\d{1,2}(?:st|nd|rd|th)?"
_DATE = rf"(?:\d{{4}}-\d{{2}}-\d{{2}}|{_MONTH}\s+{_DAY}(?:,?\s+\d{{4}})?|{_DAY}\s+(?:of\s+)?{_MONTH}(?:,?\s+\d{{4}})?)"
_PREFIX = r"(?:no more than|no less than|at least|at most|up to|within|under|less than|more than|over|exactly|by|before|after|until|from|on or before|on or after)"
_VALUE = re.compile(
    rf"(?<!\w)(?:(?P<op>{_PREFIX})\s+|(?P<symbol><=|>=|[<>≤≥])\s*)?(?:"
    rf"(?P<date>{_DATE})(?!\w)|"
    rf"(?:(?P<between>between)\s+)?"
    rf"(?P<sign>[−-])?(?:(?P<currency>{_CURRENCY})\s*)?(?P<sign2>[−-])?(?P<first>{_NUMBER})(?!\w)"
    rf"(?:\s*(?(between)and|(?:to|through|[-–—]))\s*(?P<currency2>{_CURRENCY})?\s*(?P<last>{_NUMBER})(?!\w))?"
    rf"(?P<plus>\+)?(?:[\s-]*(?P<unit>{_UNIT})(?!\w))?)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class Measure:
    kind: str
    unit: str
    raw: str
    low: Decimal | None
    high: Decimal | None
    open_low: bool = False
    open_high: bool = False


def _number(raw):
    if raw[0].isdigit() or raw[0] == ".":
        return Decimal(raw.replace(",", ""))
    return Decimal(sum(_WORDS[word] for word in re.split(r"[ -]", raw.lower())))


def _date_value(raw):
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", raw):
        return "date", Decimal(date.fromisoformat(raw).toordinal())
    parts = re.sub(r"(\d)(st|nd|rd|th)\b", r"\1", raw.lower()).replace(",", "").replace(".", "").split()
    a, b, *year = [part for part in parts if part != "of"]
    month, day = (a, b) if a in _MONTHS else (b, a)
    unit = "date" if year else "month-day"
    value = date(int(year[0]) if year else 2000, _MONTHS[month], int(day))
    return unit, Decimal(value.toordinal())


_MONEY = {alias: code for code, aliases in {
    "USD": ("$", "usd", "dollar"), "GBP": ("£", "gbp", "pound"),
    "EUR": ("€", "eur", "euro"), "INR": ("₹", "inr", "rupee"),
}.items() for alias in aliases}
_TIME = {"minute": 1, "hour": 60, "day": 1440, "calendar day": 1440, "week": 10080}


def _quantity_unit(currency, suffix):
    unit = (suffix or "").lower().rstrip("s")
    if currency and suffix and _MONEY.get(unit) != _MONEY[currency.lower()]:
        raise ValueError("conflicting annotations on an amount")
    if currency or unit in _MONEY:
        return "money", _MONEY[(currency or unit).lower()], 1
    if unit in ("percent", "percentage", "per cent", "%"):
        return "percentage", "%", 1
    if unit in _TIME:
        return "duration", "minute", _TIME[unit]
    if unit in ("business day", "working day"):
        return "duration", "business day", 1
    if unit in ("month", "year"):
        return "duration", "month", 12 if unit == "year" else 1
    return "number", "number", 1


def _measure(match):
    raw = match.group().strip()
    if match["date"]:
        unit, value = _date_value(match["date"])
        kind, last = "date", value
    else:
        if match["sign"] and match["sign2"]:
            raise ValueError("multiple signs on an amount")
        if match["currency"] and match["currency2"] and _MONEY[match["currency"].lower()] != _MONEY[match["currency2"].lower()]:
            raise ValueError("mixed currencies in a range")
        kind, unit, scale = _quantity_unit(match["currency"] or match["currency2"], match["unit"])
        value = _number(match["first"]) * scale * (-1 if match["sign"] or match["sign2"] else 1)
        last = _number(match["last"]) * scale if match["last"] else value
    symbols = {"<=": "at most", "≤": "at most", ">=": "at least", "≥": "at least", "<": "under", ">": "over"}
    op = symbols.get(match["symbol"], (match["op"] or "").lower())
    if match["plus"]:
        if op:
            raise ValueError("multiple bounds on an amount")
        op = "at least"
    if match["last"] and value > last:
        raise ValueError("reversed range")
    if match["last"] and op == "from":
        op = ""
    if op in ("at most", "up to", "within", "no more than", "by", "until", "on or before"):
        return Measure(kind, unit, raw, None, last)
    if op in ("at least", "no less than", "on or after", "from"):
        return Measure(kind, unit, raw, value, None)
    if op in ("under", "less than", "before"):
        return Measure(kind, unit, raw, None, last, open_high=True)
    if op in ("more than", "over", "after"):
        return Measure(kind, unit, raw, value, None, open_low=True)
    return Measure(kind, unit, raw, value, last)


def measures(text):
    result = []
    for match in _VALUE.finditer(text):
        try:
            result.append(_measure(match))
        except (ValueError, KeyError):
            # An invalid date or unit cannot establish an exact fact.
            result.append(Measure("unknown", "unknown", match.group(), None, None))
    return result


def _before(left, right):
    if left.high is None or right.low is None:
        return False
    return left.high < right.low or (left.high == right.low and (left.open_high or right.open_low))


def _within(inner, outer):
    low_ok = outer.low is None or (inner.low is not None and (
        inner.low > outer.low or (inner.low == outer.low and (inner.open_low or not outer.open_low))))
    high_ok = outer.high is None or (inner.high is not None and (
        inner.high < outer.high or (inner.high == outer.high and (inner.open_high or not outer.open_high))))
    return low_ok and high_ok


_PERMISSION = re.compile(r"\b(?:allow(?:s|ed)?|permit(?:s|ted)?|permissible|eligible)\b", re.I)
_MODAL = re.compile(r"\b(?:can|may)\b", re.I)


def _explicit_limit(text, item):
    lead = text.partition(item.raw)[0]
    return bool(re.search(r"\b(?:deadline|maximum|minimum|limit)\b", lead, re.I)
                or re.search(r"\bonly\s*$", lead, re.I))


def compare_measures(claim, evidence):
    """Compare quantities *after* the caller has aligned the subject and action."""
    wanted, known = measures(claim), measures(evidence)
    wording = _VALUE.sub(" ", evidence)  # "May" inside a date is not a modal.
    outcome = ("match", "Comparable policy values agree.")
    for item in wanted:
        candidates = [value for value in known if value.kind == item.kind]
        if not candidates:
            return "missing", f"The passage gives no comparable value for “{item.raw}”."
        if (len(candidates) != 1 or sum(value.kind == item.kind for value in wanted) != 1
                or candidates[0].unit != item.unit or item.kind == "unknown"):
            return "ambiguous", f"The units or the role of “{item.raw}” are unclear."
        source = candidates[0]
        narrower, wider = _within(item, source), _within(source, item)
        if narrower and wider:
            continue
        same_side = (item.high is None and source.high is None) or (item.low is None and source.low is None)
        if same_side and _explicit_limit(claim, item) and _explicit_limit(evidence, source):
            return "conflict", f"The stated policy limit changes from “{source.raw}” to “{item.raw}”."
        # A grant covers every point inside the granted interval. An event happens
        # at an unknown point inside its interval, so entailment runs the other way.
        bounded = None in (item.low, item.high, source.low, source.high)
        if bounded and (_PERMISSION.search(wording) or _MODAL.search(wording)):
            if narrower and _PERMISSION.search(wording) and not _explicit_limit(claim, item):
                if outcome[0] == "match":
                    outcome = ("match", f"The claimed “{item.raw}” falls inside the permitted “{source.raw}” window.")
                continue
            outcome = ("ambiguous", f"The passage's “{source.raw}” does not establish permission for “{item.raw}”.")
            continue
        if _before(item, source) or _before(source, item):
            return "conflict", f"The claim gives “{item.raw}”, while the passage specifies “{source.raw}”."
        if not wider:
            outcome = ("ambiguous", f"“{source.raw}” does not establish the more specific “{item.raw}”.")
        elif outcome[0] == "match":
            outcome = ("match", f"The passage's “{source.raw}” falls entirely within the claim's “{item.raw}” bound.")
    if wanted and [item.kind for item in wanted] != [item.kind for item in known]:
        return "ambiguous", "The passage gives an additional quantity or uses the quantities in a different order."
    return outcome


_GROUPS = {
    "allow": "can may allowed allows permit permits permitted permissible prohibits prohibited forbids forbidden banned",
    "require": "must requires required mandatory",
    "return": "returns returned returning",
    "refund": "refunds refunded refunding reimbursement reimbursements",
    "receive": "receives received receiving get gets obtain obtains",
    "ship": "ships shipped shipping shipment shipments",
    "replace": "replacement replacements replaced replaces",
    "repair": "repairs repaired repairing",
    "pay": "pays paid paying",
    "fee": "fees charge charges surcharge surcharges",
    "request": "requests requested requesting",
    "qualify": "qualifies qualified qualifying eligible",
    "last": "lasts lasting",
    "cost": "costs costing",
    "start": "begins begin starts starting",
    "end": "ends ending",
    "expire": "expires expired",
    "cancel": "cancels canceled cancelled cancelling canceling",
    "buy": "bought buys purchase purchases purchased",
}
_ALIAS = {word: base for base, words in _GROUPS.items() for word in words.split()}
_STOP = set("""a an the is are be been being it its this that these those to of on in for
    by at as with from do does has have and or but also then not no never
    only if unless except when while upon than per""".split())


def features(text):
    """Ordered content words. Quantities, syntax, and polarity are verified separately."""
    body = text.lower().replace("’", "'").replace("cannot", "can not").replace("can't", "can not")
    body = body.replace("won't", "will not").replace("n't", " not")
    body = re.sub(r"\b(\w+)'s\b", r"\1", body)
    body = _VALUE.sub(" ", body)
    result = []
    # Keep digits in unparsed terms such as identifiers and unfamiliar date formats.
    for token in re.findall(r"[^\W_]+", body, re.UNICODE):
        if token in _STOP:
            continue
        if token in _ALIAS:
            token = _ALIAS[token]
        elif len(token) > 4 and token.endswith("ies"):
            token = token[:-3] + "y"
        elif re.search(r"(ss|sh|ch|x|z)es$", token):
            token = token[:-2]
        elif len(token) > 3 and token.endswith("s") and not token.endswith(("ss", "us", "is")):
            token = token[:-1]
        result.append(token)
    return result
