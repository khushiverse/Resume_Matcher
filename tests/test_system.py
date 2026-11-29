"""Run with:  pytest -q"""
import io
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from matcher.config import recommendation  # noqa: E402
from matcher.data import dev_test_split, load_pairs, validate_and_clean  # noqa: E402
from matcher.io import InputError, read_document, read_pdf  # noqa: E402
from matcher.parsing import (parse_jd, parse_resume, required_experience_years,  # noqa: E402
                             years_from_dates)
from matcher.predict import predict  # noqa: E402
from matcher.skills import extract_skills  # noqa: E402

SAMPLES = ROOT / "data" / "sample"
JOB = (SAMPLES / "job_data_analyst.txt").read_text()
STRONG = (SAMPLES / "resume_strong.txt").read_text()
WEAK = (SAMPLES / "resume_weak.txt").read_text()


def test_skill_boundaries():
    assert extract_skills("JavaScript developer") == {"JavaScript"}      # not also "Java"
    assert {"C++", "C#", ".NET"} <= extract_skills("C++, C#, .NET")
    assert "Excel" not in extract_skills("We want people who excel in teams")
    assert {"R", "Go"} <= extract_skills("Skills: Python, R, Go")
    assert "Go" not in extract_skills("We go the extra mile")
    assert "CAD" not in extract_skills("Salary: CAD 90,000")


def test_skill_aliases():
    assert extract_skills("sklearn, K8s, PowerBI") == {"scikit-learn", "Kubernetes", "Power BI"}


def test_overlapping_jobs_are_counted_once():
    text = "Jan 2020 - Jan 2022\nJan 2021 - Jan 2023"
    assert years_from_dates(text, (2026, 1)) == 3.0


def test_present_uses_reference_date():
    assert years_from_dates("2024 - Present", (2026, 1)) == 2.0


@pytest.mark.parametrize("text,years", [
    ("Minimum of 5 years of experience", 5),
    ("3–5 years experience in design".replace("–", "-"), 3),
    ("10+ years of experience, including 4 years of experience leading teams", 10),
    ("For over 50 years, our experienced company has served clients", None),
    ("Great communication", None),
])
def test_required_years(text, years):
    assert required_experience_years(text) == years


def test_resume_parsing():
    r = parse_resume(STRONG, (2026, 11))
    assert r["experience_years"] == 3 and r["education_level"] == 3
    assert {"Python", "SQL", "Tableau"} <= r["skills"]
    assert "asha.verma@example.com" not in r["text"] and "Asha Verma" not in r["text"]


def test_jd_parsing_separates_preferred_skills():
    j = parse_jd(JOB)
    assert j["experience_years"] == 2 and j["title"] == "Data Analyst"
    assert "SQL" in j["required_skills"]
    assert {"AWS", "Airflow"} == set(j["preferred_skills"])


def test_split_has_no_job_leakage():
    df, _ = validate_and_clean(load_pairs("train"))
    dev, test, _, _ = dev_test_split(df)
    assert not set(dev.jd) & set(test.jd)
    assert not set(dev.resume) & set(test.resume)


def test_prediction_output_contract():
    result = predict(STRONG, JOB)
    for key in ("match_score", "skills_match", "experience_match", "missing_skills", "recommendation"):
        assert key in result
    assert 0 <= result["match_score"] <= 100


def test_strong_beats_weak():
    assert predict(STRONG, JOB)["match_score"] > predict(WEAK, JOB)["match_score"] + 20


def test_pdf_and_text_agree():
    from_pdf = predict(SAMPLES / "resume_strong.pdf", SAMPLES / "job_data_analyst.pdf")
    from_txt = predict(STRONG, JOB)
    assert from_pdf["skills_match"] == from_txt["skills_match"]
    assert abs(from_pdf["match_score"] - from_txt["match_score"]) < 5


def test_no_matching_skill_is_never_shortlisted():
    assert predict(WEAK, JOB)["recommendation"] != "Shortlist"


def test_low_experience_is_not_shortlisted():
    result = predict((SAMPLES / "resume_partial.txt").read_text(), JOB)
    assert result["experience_match"] == "Low" and result["recommendation"] != "Shortlist"


@pytest.mark.parametrize("bad", ["", "too short", None, 42])
def test_bad_input_is_rejected(bad):
    with pytest.raises(InputError):
        predict(bad, JOB)


def test_corrupt_pdf_and_wrong_type(tmp_path):
    with pytest.raises(InputError):
        read_pdf(io.BytesIO(b"not a pdf"))
    other = tmp_path / "resume.exe"
    other.write_bytes(b"x")
    with pytest.raises(InputError):
        read_document(other)


def test_thresholds():
    assert [recommendation(s) for s in (0.60, 0.35, 0.34)] == ["Shortlist", "Review", "Not Shortlisted"]


def test_campuspe_output_fields():
    import json
    result = predict(STRONG, JOB)
    for key in ("suitability", "matched_skills", "missing_mandatory_requirements",
                "experience_assessment", "qualification_assessment", "explanation", "score_meaning"):
        assert key in result
    assert result["suitability"] in ("Suitable", "Partially Suitable", "Unsuitable")
    json.dumps(result)


def test_missing_information_is_not_a_confirmed_mismatch():
    result = predict("Worked with Excel and reporting dashboards for a retail team across several quarters. " * 3, JOB)
    statuses = {r["status"] for r in result["missing_mandatory_requirements"]}
    assert "confirmed_mismatch" not in statuses or result["experience_assessment"]["status"] == "confirmed_mismatch"
