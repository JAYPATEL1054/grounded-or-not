"""Small, conservative clause splitter for plain-text policies and answers."""

import re


_BREAK = re.compile(r"(?<=[.!?])[ \t]+|(?:\r?\n)+")
_ABBREVIATION = re.compile(
    r"(?:\b(?:mr|mrs|ms|dr|prof|sr|jr|vs|no|e\.g|i\.e|jan|feb|"
    r"mar|apr|jun|jul|aug|sep|sept|oct|nov|dec)|\b(?:[a-z]\.)+[a-z])\.$",
    re.I,
)
_BULLET = re.compile(r"(?:[-*•]|\d+[.)])\s+")
_COORDINATOR = re.compile(r"\s*;\s*|,?\s+(?:and|but|yet)\s+", re.I)
_LIMITER = re.compile(
    r"(?:except\b|unless\b|however\b|provided (?:that\b)?|only (?:if|when|for)\b|"
    r"(?:this|that|it) (?:policy |offer |rate |benefit |service |discount |rule )?"
    r"(?:only |also )?(?:applies|excludes|requires|covers|is limited to|is available only|"
    r"(?:does not|doesn['’]t) (?:apply|cover|include|extend to)|"
    r"(?:is not|isn['’]t) (?:available|valid|offered|permitted))\b)", re.I,
)
# Limiting clauses can qualify both sides of a conjunction. Keep them together.
_SCOPE = re.compile(r"\b(?:if|unless|except|provided|when|subject to|only if)\b", re.I)
_AUX = r"(?:can(?:not)?|could|may|must|will|shall|should|would|do(?:es)?|did)"
_VERB = re.compile(
    rf"\b(?:{_AUX}|am|is|are|was|were|has|have|"
    r"(?:accept|allow|apply|arrive|begin|borrow|cancel|charge|collect|cost|cover|end|expire|"
    r"extend|get|include|issue|last|need|offer|open|pay|process|provide|qualify|"
    r"receive|refund|replace|request|require|reserve|return|send|ship|start|submit|take|"
    r"use|waive)s?|applies|qualifies)\b", re.I,
)
_MODAL = re.compile(r"^(?:can|could|may|must|will|shall|should|would)\b", re.I)
_FINITE = re.compile(rf"^(?:{_AUX}|am|is|are|was|were|has|have)\b", re.I)


def _sentence_spans(text):
    """Yield source offsets, protecting decimals, initials and common abbreviations."""
    start = 0
    for boundary in _BREAK.finditer(text):
        prefix = text[start:boundary.start()].strip()
        if "\n" not in boundary.group():
            time_ends_sentence = (
                prefix.lower().endswith(("a.m.", "p.m."))
                and text[boundary.end():boundary.end() + 1].isupper()
            )
            if not time_ends_sentence and (
                _ABBREVIATION.search(prefix) or re.search(r"(?:^|\s)[A-Z]\.$", prefix)
            ):
                continue
            if re.fullmatch(r"\d+\.", prefix):  # A numbered list marker.
                continue
        if prefix:
            yield start, boundary.start()
        start = boundary.end()
    if text[start:].strip():
        yield start, len(text)


def reference_passages(reference: str) -> list[str]:
    """Return quotable passages, attaching explicit follow-on qualifications."""
    spans = []
    for start, end in _sentence_spans(reference):
        if spans and _LIMITER.match(reference[start:end].strip()):
            previous_start, previous_end = spans[-1]
            if not re.search(r"\n\s*\n", reference[previous_end:start]):
                spans[-1] = previous_start, end
                continue
        spans.append((start, end))
    return [reference[start:end].strip() for start, end in spans]


def first_sentence(passage: str) -> str:
    """A reference passage has further sentences only if a qualification was attached."""
    start, end = next(_sentence_spans(passage), (0, 0))
    return passage[start:end].strip()


def _predicate(clause):
    # Skip the first word so that noun/verb homographs such as "Refunds" or
    # "Support" can be subjects. An auxiliary is a stronger cue than a homograph.
    first = re.match(r"\S+\s+", clause)
    if not first:
        return None
    verbs = list(_VERB.finditer(clause, first.end()))
    return next((v for v in verbs if _FINITE.match(v.group())), verbs[0] if verbs else None)


def _split(sentence):
    start, inherited = 0, ""
    for separator in _COORDINATOR.finditer(sentence):
        left = sentence[start:separator.start()].strip()
        right = sentence[separator.end():].strip()
        if not left or not right:
            continue
        standalone = (inherited + left).strip()
        # A semicolon explicitly marks independent clauses.
        if ";" in separator.group():
            if _LIMITER.match(right) or _SCOPE.search(left):
                continue
            yield left, standalone
            start, inherited = separator.end(), ""
            continue
        if _SCOPE.search(sentence):
            continue
        next_clause = _COORDINATOR.split(right, maxsplit=1)[0]
        verb = _predicate(standalone)
        if not verb:
            continue
        prefix = ""
        head = _VERB.match(next_clause)
        # In "returns cost $5", "returns" is the subject of "cost".
        subject_like = head and not _FINITE.match(head.group()) and _VERB.match(
            next_clause[head.end():].lstrip()
        )
        if head and not subject_like:
            # A second verb phrase can share a subject and a modal with the first.
            # Avoid splitting "can buy and return items" before the shared object.
            tail = standalone[verb.end():].strip()
            if not tail or (
                _MODAL.match(verb.group()) and len(tail.split()) == 1 and not _FINITE.match(next_clause)
            ):
                continue
            if re.search(r"\b(?:not|never|cannot|only)\b|n't\b", standalone, re.I):
                continue
            prefix = standalone[:verb.start()]
            if _MODAL.match(verb.group()) and not _FINITE.match(next_clause):
                prefix += verb.group() + " "
        elif not _predicate(next_clause):
            continue
        yield left, standalone
        start, inherited = separator.end(), prefix
    remainder = sentence[start:].strip()
    if remainder:
        yield remainder, (inherited + remainder).strip()


def extract_claims(answer: str) -> list[tuple[str, str]]:
    """Return (original clause, standalone clause for verification) pairs."""
    claims = []
    for start, end in _sentence_spans(answer):
        sentence = answer[start:end].strip()
        marker = _BULLET.match(sentence)
        if marker:
            sentence = sentence[marker.end():]
        courtesy = re.fullmatch(r"(?:hi|hello|thanks|thank you|you're welcome|you’re welcome)[.!]*", sentence, re.I)
        if courtesy or sentence.endswith("?") or not re.search(r"\w", sentence):
            continue
        claims.extend(_split(sentence))
    return claims
