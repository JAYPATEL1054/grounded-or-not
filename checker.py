"""Check short English policy claims against the supplied reference document."""

import argparse
import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer

from claims import extract_claims, first_sentence, reference_passages
from facts import compare_measures, features, measures


@dataclass(frozen=True)
class Assessment:
    verdict: str
    reason: str


SUPPORTED = "SUPPORTED"
CONTRADICTED = "CONTRADICTED"
UNSUPPORTED = "UNSUPPORTED"
UNCERTAIN = "UNCERTAIN"

_GUARD = re.compile(
    r"\b(only if|only when|if|when|unless|except(?: for)?|provided(?: that)?|"
    r"as long as|subject to|only for|only with)\b", re.I
)
_NEGATION = re.compile(
    r"\b(?:no|not|never|cannot|non[- ]?refundable|non[- ]?transferable|"
    r"prohibits?|prohibited|forbids?|forbidden|banned|disallowed)\b|n['’]t\b", re.I
)
_UNIVERSAL = re.compile(r"\b(?:all|every|always|any|regardless)\b", re.I)
_OPPOSITES = (("opened", "unopened"), ("used", "unused"), ("sealed", "unsealed"))


def _negative(text):
    text = re.sub(r"\b(?:no|not) (?:more|less|later|earlier|fewer) than\b", "", text, flags=re.I)
    return bool(_NEGATION.search(text))


def _scope(text):
    """Separate a rule from a leading or trailing explicit condition."""
    guard = _GUARD.search(text)
    if not guard:
        return text, "", ""
    before, after = text[:guard.start()].strip(" ,"), text[guard.end():].strip()
    if not before and "," in after:
        condition, main = after.split(",", 1)
        return main.strip(), guard.group().lower(), condition
    return before, guard.group().lower(), after


def _words(text):
    text = re.sub(r"\bnon[- ]?(refundable|transferable)\b", r"\1", text, flags=re.I)
    return features(re.sub(r"\b(?:only|all|every|always|regardless)\b", "", text, flags=re.I))


def _literal(text):
    return " ".join(text.casefold().split()).strip(" .!?")


def _roles(text):
    """Keep each quantity anchored to its position among the content words."""
    slots, chunks, start = [], [], 0
    for measure in measures(text):
        pos = text.index(measure.raw, start)
        slots.append((measure.kind, len(_words(text[:pos]))))
        chunks.append(text[start:pos])
        start = pos + len(measure.raw)
    chunks.append(text[start:])
    links = re.findall(r"\b(?:from|to|by|in|for|per|instead of|without|with|before|after|or|and)\b",
                       " ".join(chunks).lower())
    return slots, links


def _assess(claim, evidence):
    if _literal(claim) == _literal(evidence):
        return Assessment(SUPPORTED, "The passage states this claim directly.")

    # An attached follow-on qualification is part of the evidence. Never quote
    # the first sentence as unconditional support when the next narrows it.
    primary = first_sentence(evidence)
    if primary != evidence:
        first = _assess(claim, primary)
        if first is not None and first.verdict != UNSUPPORTED:
            return Assessment(UNCERTAIN, "The next sentence qualifies this rule. Its scope needs review.")
        return first

    main, guard, condition = _scope(claim)
    policy, policy_guard, policy_condition = _scope(evidence)
    terms, policy_terms = _words(main), _words(policy)
    if not terms or not policy_terms or not set(terms).intersection(policy_terms):
        return None

    # 'Except for X' reverses the main rule for exactly the named group.
    # Match the complete restatement, so a claim about some other group cannot conflict.
    if policy_guard.startswith("except") and not guard:
        exception_terms = _words(policy + " " + policy_condition)
        if terms == exception_terms and measures(claim) == measures(policy + " " + policy_condition):
            if _negative(main) == _negative(policy):
                return Assessment(CONTRADICTED, "The claim applies the rule to a group the passage explicitly excludes.")
            return Assessment(SUPPORTED, "The claim restates the explicit exclusion.")

    # 'Only unopened kits qualify' excludes opened kits, but does not tell us
    # whether a particular unspecified kit qualifies.
    exclusive = bool(re.search(r"\bonly\b", policy, re.I))
    if exclusive and not (guard or policy_guard):
        for first, second in _OPPOSITES:
            for actual, opposite in ((first, second), (second, first)):
                if re.search(rf"\b{actual}\b", policy, re.I):
                    changed = re.sub(rf"\b{actual}\b", opposite, policy, flags=re.I)
                    if terms == _words(changed) and _negative(main) == _negative(policy):
                        if compare_measures(main, policy)[0] == "match":
                            return Assessment(CONTRADICTED, "The policy explicitly limits eligibility to the opposite condition.")

    if exclusive or policy_guard:
        instance = [term for term in terms if term not in {"my", "your", "our", "their"}]
        if instance != terms and instance and set(instance) <= set(policy_terms):
            return Assessment(UNCERTAIN, "The policy gives an eligibility condition. The claim does not establish that this instance meets it.")

    if terms != policy_terms:
        if set(terms) == set(policy_terms):
            return Assessment(UNCERTAIN, "The same terms appear in a different order. Their roles need review.")
        if set(terms) < set(policy_terms):
            return Assessment(UNCERTAIN, "The policy includes a qualification or detail the claim omits.")
        missing = [word for word in terms if word not in policy_terms]
        details = ", ".join(dict.fromkeys(missing))
        return Assessment(UNSUPPORTED, f"The passage leaves the following detail unverified ({details}).")

    if guard != policy_guard or _literal(condition) != _literal(policy_condition):
        return Assessment(UNCERTAIN, "The policy and claim apply under different or unspecified conditions.")
    if bool(_UNIVERSAL.search(main)) != bool(_UNIVERSAL.search(policy)):
        return Assessment(UNCERTAIN, "The passage and claim differ in how broadly they apply the rule.")
    if re.search(r"\bonly\b", main, re.I) and not exclusive:
        return Assessment(UNSUPPORTED, "The passage does not say the rule is exclusive.")
    if exclusive and not re.search(r"\bonly\b", main, re.I):
        return Assessment(UNCERTAIN, "The policy names a necessary condition. It does not establish that the condition alone is sufficient.")

    # Avoid letting small linking words change the meaning of normalized terms.
    slots, links = _roles(main)
    policy_slots, policy_links = _roles(policy)
    if links != policy_links:
        return Assessment(UNCERTAIN, "The relationship between the matching terms differs.")
    if [kind for kind, _ in slots] == [kind for kind, _ in policy_slots] and slots != policy_slots:
        return Assessment(UNCERTAIN, "A quantity appears to describe a different part of the claim.")

    status, reason = compare_measures(main, policy)
    if status == "missing":
        return Assessment(UNSUPPORTED, reason)
    if status == "ambiguous":
        return Assessment(UNCERTAIN, reason)
    if Counter(m.kind for m in measures(policy)) - Counter(m.kind for m in measures(main)):
        return Assessment(UNCERTAIN, "The policy specifies a value or limit that the claim omits.")
    if status == "conflict":
        if _negative(main) or _negative(policy):
            return Assessment(UNCERTAIN, "The quantity and its negated context need joint interpretation.")
        return Assessment(CONTRADICTED, reason)
    if _negative(main) != _negative(policy):
        return Assessment(CONTRADICTED, "The policy states the opposite polarity for the same fact.")
    if _negative(main) and _literal(main) != _literal(policy):
        return Assessment(UNCERTAIN, "Both statements contain negation. The rules cannot establish that it applies to the same phrase.")
    return Assessment(SUPPORTED, reason if measures(main) else "The policy states the same fact using equivalent terms.")


def _candidates(reference):
    # Preserve the whole original quotation even for clauses with inherited subjects.
    candidates = []
    for passage in reference_passages(reference):
        parts = extract_claims(passage)
        if first_sentence(passage) != passage:
            candidates.append((passage, passage))
        else:
            candidates.extend((standalone, passage) for _, standalone in parts)
    return candidates


def _retrieval_terms(text):
    return features(text) + [m.raw.casefold() for m in measures(text)]


def _verify(original, standalone, ranked):
    considered = []
    for score, candidate, quote in ranked:
        judgment = _assess(standalone, candidate)
        if judgment is not None and (score > 0 or judgment.verdict != UNSUPPORTED):
            considered.append((judgment, quote, score))

    best_by_verdict = {}
    for judgment, quote, score in considered:
        best_by_verdict.setdefault(judgment.verdict, (judgment, quote, score))
    extra = []
    if SUPPORTED in best_by_verdict and CONTRADICTED in best_by_verdict:
        _, quote, score = best_by_verdict[SUPPORTED]
        other = best_by_verdict[CONTRADICTED][1]
        if other != quote:
            extra.append(other)
        judgment = Assessment(UNCERTAIN, "The reference contains both supporting and conflicting statements about this fact.")
    else:
        default = (Assessment(UNSUPPORTED, "No relevant policy passage establishes this claim."), None, None)
        preference = (SUPPORTED, CONTRADICTED, UNCERTAIN, UNSUPPORTED)
        judgment, quote, score = next(
            (best_by_verdict[label] for label in preference if label in best_by_verdict),
            default,
        )
    result = dict(claim=original, verdict=judgment.verdict, evidence=quote,
                  explanation=judgment.reason, similarity=None if score is None else round(score, 4))
    if extra:
        result["additional_evidence"] = extra
    return result


def check_groundedness(reference: str, answer: str) -> dict:
    """Return JSON-compatible claim results and counts for two plain-text strings."""
    if not isinstance(reference, str) or not isinstance(answer, str):
        raise TypeError("Reference and answer must be plain-text strings.")
    if not reference.strip():
        raise ValueError("A nonempty reference document is required.")
    claims = extract_claims(answer)
    candidates = _candidates(reference)
    scores = None
    if claims and any(_retrieval_terms(candidate) for candidate, _ in candidates):
        vectorizer = TfidfVectorizer(analyzer=_retrieval_terms)
        documents = vectorizer.fit_transform(candidate for candidate, _ in candidates)
        queries = vectorizer.transform(standalone for _, standalone in claims)
        scores = (queries @ documents.T).toarray().clip(0, 1)
    results = []
    for i, (original, standalone) in enumerate(claims):
        ranked = [(float(scores[i, j]) if scores is not None else 0.0, text, quote)
                  for j, (text, quote) in enumerate(candidates)]
        ranked.sort(key=lambda item: item[0], reverse=True)
        results.append(_verify(original, standalone, ranked))

    counts = Counter(result["verdict"] for result in results)
    total = len(results)
    overall = "Inconclusive"
    if total and counts[SUPPORTED] == total:
        overall = "Fully Grounded"
    elif counts[SUPPORTED]:
        overall = "Partially Grounded"
    elif counts[UNSUPPORTED] or counts[CONTRADICTED]:
        overall = "Not Grounded"
    summary = {label.lower(): counts[label] for label in (SUPPORTED, UNSUPPORTED, CONTRADICTED, UNCERTAIN)}
    summary.update(total=total, groundedness_score=100 * counts[SUPPORTED] / total if total else None,
                   overall_verdict=overall)
    return {"claims": results, "summary": summary}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, help="UTF-8 policy text file")
    parser.add_argument("--answer", type=Path, help="UTF-8 answer text file")
    parser.add_argument("--example", type=int, metavar="N", help="run fictional example N (starting at 1)")
    args = parser.parse_args()
    try:
        if args.example is not None:
            if args.reference or args.answer:
                parser.error("Choose either --example or the two input files.")
            cases = json.loads(Path(__file__).with_name("examples.json").read_text(encoding="utf-8"))
            if not 1 <= args.example <= len(cases):
                parser.error(f"--example must be between 1 and {len(cases)}.")
            case = cases[args.example - 1]
            reference, answer = case["reference"], case["answer"]
        else:
            if args.reference is None or args.answer is None:
                parser.error("Supply both --reference and --answer, or use --example.")
            reference, answer = (path.read_text(encoding="utf-8-sig") for path in (args.reference, args.answer))
        result = check_groundedness(reference, answer)
    except (OSError, ValueError) as error:
        parser.exit(2, f"Input error: {error}\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
