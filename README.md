# Grounded or Not

A local Python checker that asks whether the supplied policy supports each factual claim in an AI answer. Each result includes the original claim, a verdict, a reason, and a verbatim passage when relevant evidence is available. The intended inputs are short English customer-support policies and answers. All included policies are fictional.

## Run a first check

Use Python 3.11–3.13. The project was tested with Python 3.13.7. From the project directory, create and activate a virtual environment.

```sh
python -m venv .venv
```

On Windows PowerShell, run `.\.venv\Scripts\Activate.ps1`. On macOS or Linux, run `source .venv/bin/activate`. Install the core dependency and run the mixed-answer example.

```sh
python -m pip install -r requirements.txt
python checker.py --example 3
```

To check your own UTF-8 text files, run the following command. It writes the report as JSON to standard output.

```sh
python checker.py --reference policy.txt --answer answer.txt
```

The same checker is available from Python. Package installation requires access to the packages. Verification itself runs offline, without an account, key, or model download.

```python
from checker import check_groundedness

report = check_groundedness(
    reference="Digital passes are not refundable.",
    answer="Digital passes are refundable.",
)
print(report["claims"][0])
```

The function returns this report for those inputs.

```json
{
  "claims": [{
    "claim": "Digital passes are refundable.",
    "verdict": "CONTRADICTED",
    "evidence": "Digital passes are not refundable.",
    "explanation": "The policy states the opposite polarity for the same fact.",
    "similarity": 1.0
  }],
  "summary": {
    "supported": 0, "unsupported": 0, "contradicted": 1, "uncertain": 0,
    "total": 1, "groundedness_score": 0.0, "overall_verdict": "Not Grounded"
  }
}
```

The cosine score of 1.0 in this example is intentional. The retrieval representation contains the same policy terms on both sides. Checking negation against the original text reveals the contradiction. Similarity measures retrieval relevance on a 0–1 scale and has no calibrated interpretation as factual confidence.

## Optional web interface

```sh
python -m pip install -r requirements-ui.txt
python -m streamlit run app.py --server.address 127.0.0.1 --browser.gatherUsageStats false
```

Select a fictional example or enter your own text, then choose **Check Groundedness**. The interface shows the overall result, counts, original claims, highlighted source passages, and explanations. The interface, CLI, and tests call the same Python function.

## How it works

1. **Extract claims.** `claims.py` splits sentences and common coordinated clauses. A shared subject can be restored for verification while the displayed claim stays verbatim. Decimal amounts and common abbreviations survive splitting. Direct questions and simple greetings are skipped. Compound conditions with unclear scope stay together.
2. **Retrieve policy evidence.** `checker.py` fits a scikit-learn TF-IDF vectorizer on the reference passages. It ranks them by cosine similarity to each claim using normalized words and quantity expressions. For short policies, checking every ranked candidate is cheap and preserves conflicting evidence lower in the ranking. The quotation comes from the original document.
3. **Check each candidate.** Exact statements are the simplest case. For other wording, the verifier checks the order of content words, a small synonym list, scope, linking words, polarity, and the values attached to those words. `facts.py` compares typed amounts, percentages, dates and durations, including bounds and compatible units. An upper bound of 14 days, for instance, cannot establish an exact duration of 8 days.
4. **Resolve evidence and aggregate.** A matching statement and an explicitly conflicting statement about the same claim yield **UNCERTAIN**. Both passages are returned when they differ. On an unsupported claim, a retrieved passage provides context for the explanation. A null evidence field means no relevant passage was found.

| Claim verdict | Decision |
| --- | --- |
| SUPPORTED | A passage establishes the material details according to the verification rules. |
| UNSUPPORTED | A claim or an added detail has insufficient evidence in the supplied reference. |
| CONTRADICTED | A passage explicitly conflicts with the claim on the same policy fact. |
| UNCERTAIN | Relevant evidence leaves the scope, relationship, or quantity unresolved, or the reference conflicts with itself. |

**Groundedness** is `100 × supported / total evaluated claims`. A nonempty report with only supported claims is **Fully Grounded**. Any mixture of supported and other claims is **Partially Grounded**. With zero supported claims, any unsupported or contradicted claim yields **Not Grounded**. All-uncertain results yield **Inconclusive** and score 0%. Zero evaluated claims yield **Inconclusive** with a null score because the denominator is zero. A blank reference raises `ValueError` in Python and produces an input error in the CLI.

## Evaluation

```sh
python -m unittest discover -s tests -v
```

`examples.json` contains eight cases with expected per-claim and overall verdicts. The checker never uses these labels for inference. The regression suite also uses separate inputs to check UTF-8 CLI/API parity, misleading fees from other services, conflicting evidence, compound subjects, unsupported additions, units, percentages, dates, scope and empty input.

**Observed results on Python 3.13.7.** All 19 unittest methods passed. All 10 claim labels and all 8 overall verdicts in the fictional examples matched their expectations. The Streamlit interaction checks covered example selection, custom inputs, blank-reference validation, clearing stale results after edits, and highlighting both passages in a conflicting policy. The local server also passed its HTTP health check.

| Example | Expected overall result | Supported / total |
| --- | --- | --- |
| Two accurate service fees | Fully Grounded | 2/2 |
| Unlisted storage benefit | Not Grounded | 0/1 |
| Accurate fee plus invented benefit | Partially Grounded | 1/2 |
| Repair fee attributed to replacement | Not Grounded | 0/1 |
| Reversed refund eligibility | Not Grounded | 0/1 |
| Unknown condition of a particular kit | Inconclusive | 0/1 |
| Opened kit explicitly excluded | Not Grounded | 0/1 |
| Return-window paraphrase | Fully Grounded | 1/1 |

## Design trade-offs and limitations

Deterministic rules make a changed fee or a missing condition easy to explain. TF-IDF supplies ranked, inspectable evidence at low cost. Embeddings could retrieve a broader set of paraphrases, but semantically similar sentences can still disagree about a price or entitlement. A local natural language inference model could evaluate entailment more broadly at the cost of additional dependencies, model weights and evaluation work.

The rules cannot establish full semantic entailment. Unfamiliar paraphrases may be labeled unsupported. Pronoun resolution, nested exceptions, multiple same-type quantities and inferences requiring several passages are limited. The checker can also miss a restriction expressed in an unfamiliar form. A passing example set measures these specific behaviors and supplies no estimate of accuracy on other policies.

One useful next improvement would be a second-stage local entailment model for ambiguous claim–passage pairs. Evaluate it on a separately labeled set of paraphrases and near-identical contradictions, tracking false support before adopting it.

## AI assistance

OpenAI Codex assisted with the design, Python implementation, fictional examples, tests, and documentation. The project uses original example policies and requires no employer data or external AI service.
