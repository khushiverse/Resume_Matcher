"""Basic web UI:  streamlit run app.py"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import streamlit as st  # noqa: E402

from matcher.io import InputError, read_pdf  # noqa: E402
from matcher.predict import predict  # noqa: E402

SAMPLES = Path(__file__).resolve().parent / "data" / "sample"

st.set_page_config(page_title="Resume - Job Matcher", layout="wide")
st.title("Resume - Job Description Matcher")
st.caption("Decision support only. A person should make every hiring decision.")

use_sample = st.toggle("Fill with a fictional example", value=False)


def document_input(column, label, sample_file, key):
    with column:
        st.subheader(label)
        upload = st.file_uploader(f"Upload {label.lower()} (PDF or TXT)", type=["pdf", "txt"], key=f"{key}_file")
        sample = (SAMPLES / sample_file).read_text(encoding="utf-8") if use_sample else ""
        pasted = st.text_area("...or paste the text", value=sample, height=260, key=f"{key}_text_{use_sample}")
    if upload is None:
        return pasted
    if upload.name.lower().endswith(".pdf"):
        return read_pdf(upload)
    return upload.getvalue().decode("utf-8", errors="replace")


left, right = st.columns(2)
try:
    jd_text = document_input(left, "Job description", "job_data_analyst.txt", "jd")
    resume_text = document_input(right, "Resume", "resume_strong.txt", "resume")
except InputError as exc:
    st.error(str(exc))
    st.stop()

if st.button("Match", type="primary"):
    try:
        with st.spinner("Scoring..."):
            result = predict(resume_text, jd_text)
    except (InputError, FileNotFoundError) as exc:
        st.error(str(exc))
        st.stop()

    a, b, c, d = st.columns(4)
    a.metric("Overall match", f"{result['match_score']}%")
    b.metric("Required skills", result["skills_match"])
    c.metric("Experience", result["experience_match"])
    d.metric("Recommendation", result["recommendation"])
    st.progress(min(int(result["match_score"]), 100))
    st.subheader(f"Suitability: {result['suitability']}")
    st.info(result["explanation"])
    st.caption("Score meaning: " + result["score_meaning"])
    e1, e2 = st.columns(2)
    e1.markdown(f"**Experience:** {result['experience_assessment']['status']}  \n{result['experience_assessment']['detail']}")
    e2.markdown(f"**Qualification:** {result['qualification_assessment']['status']}  \n{result['qualification_assessment']['detail']}")
    st.markdown("**Missing mandatory requirements** (not_evidenced / information_missing = unproven, confirmed_mismatch = resume states a shortfall)")
    st.table(result["missing_mandatory_requirements"] or [{"requirement": "None", "status": "-"}])
    for warning in result["warnings"]:
        st.warning(warning)

    def bullet(items):
        return "\n".join(f"- {i}" for i in items) if items else "_None detected_"

    x, y, z = st.columns(3)
    x.subheader("Matched skills"); x.markdown(bullet(result["matched_skills"]))
    y.subheader("Missing skills"); y.markdown(bullet(result["missing_skills"]))
    z.subheader("Preferred skills missing"); z.markdown(bullet(result["preferred_skills_missing"]))

    with st.expander("What was read from the documents (check this for parsing mistakes)"):
        st.json({"candidate": result["candidate"], "job": result["job"]})
    with st.expander("Raw JSON"):
        st.json(result)
    st.download_button("Download JSON", json.dumps(result, indent=2), "match_result.json", "application/json")
