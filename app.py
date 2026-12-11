"""Local Streamlit interface for the groundedness checker."""

import json
from html import escape
from pathlib import Path

import streamlit as st

from checker import check_groundedness


st.set_page_config(page_title="Grounded or Not", layout="centered")
cases = json.loads(Path(__file__).with_name("examples.json").read_text(encoding="utf-8"))
examples = {case["name"]: case for case in cases}


def load_example():
    case = examples.get(st.session_state.example, {})
    st.session_state.reference = case.get("reference", "")
    st.session_state.answer = case.get("answer", "")


def show_claim(claim):
    colors = {"SUPPORTED": "green", "UNSUPPORTED": "gray", "CONTRADICTED": "red", "UNCERTAIN": "orange"}
    with st.container(border=True):
        st.badge(claim["verdict"].title(), color=colors[claim["verdict"]])
        st.html(f"<strong>{escape(claim['claim'])}</strong>")
        st.html(f"<p>{escape(claim['explanation'])}</p>")
        quotes = [quote for quote in [claim["evidence"], *claim.get("additional_evidence", [])] if quote]
        if quotes:
            st.caption("Reference evidence")
            for quote in quotes:
                st.html(
                    '<blockquote style="margin:0;white-space:pre-wrap;overflow-wrap:anywhere">'
                    '<mark style="background:#f7e7ad;color:#32290d">'
                    f"{escape(quote)}</mark></blockquote>"
                )
        else:
            st.caption("No relevant passage retrieved.")
        if claim["similarity"] is not None:
            st.caption(f"Retrieval similarity · {claim['similarity']:.3f} (TF-IDF cosine)")


st.title("Grounded or Not")
st.write("Check each claim in an AI answer against a reference document.")
st.selectbox("Example", [*examples, "Custom input"], key="example", on_change=load_example)
if "reference" not in st.session_state:
    load_example()

left, right = st.columns(2)
left.text_area("Reference document", key="reference", height=180)
right.text_area("AI-generated answer", key="answer", height=180)
if st.button("Check Groundedness", type="primary"):
    if not st.session_state.reference.strip():
        st.error("Enter a reference document to check the answer.")
        st.stop()
    result = check_groundedness(st.session_state.reference, st.session_state.answer)
    summary = result["summary"]
    st.divider()
    verdict, score = st.columns([2, 1])
    verdict.metric("Overall verdict", summary["overall_verdict"])
    percentage = summary["groundedness_score"]
    score.metric("Groundedness", "—" if percentage is None else f"{percentage:.1f}%")
    total = summary["total"]
    st.caption(
        f"{total} {'claim' if total == 1 else 'claims'} · {summary['supported']} supported · "
        f"{summary['unsupported']} unsupported · {summary['contradicted']} contradicted · "
        f"{summary['uncertain']} uncertain"
    )
    if result["claims"]:
        st.subheader("Claim results")
        st.caption("Similarity measures wording overlap. The verdict comes from checking the evidence.")
        for item in result["claims"]:
            show_claim(item)
    else:
        st.info("Enter an answer with a factual claim to calculate a score.")
