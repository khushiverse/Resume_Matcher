"""The inference pipeline: predict(resume_data, job_description) -> dict."""
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .config import MODEL_DIR, ROOT, SUITABILITY, recommendation
from .io import MIN_WORDS, InputError, read_document
from .parsing import EDUCATION_LEVELS, SENIORITY_NAMES, parse_jd, parse_resume


@lru_cache(maxsize=4)
def load_model(version: str | None = None):
    path = (ROOT / "models" / version if version else MODEL_DIR) / "model.joblib"
    if not path.exists():
        raise FileNotFoundError(f"No model at {path}. Run: python scripts/train.py")
    bundle = joblib.load(path)   # only load model files you created yourself (pickle format)
    bundle["pipeline"].named_steps["features"].set_params(as_of=None)   # "Present" = today
    return bundle


def _as_text(data, label: str) -> str:
    if isinstance(data, Path):
        data = read_document(data)
    elif isinstance(data, dict):
        data = data.get("text", "")
    if not isinstance(data, str) or len(data.split()) < MIN_WORDS:
        raise InputError(f"The {label} is empty or too short (need at least {MIN_WORDS} words).")
    return data


def _experience_match(years, required) -> str:
    if required is None:
        return "Not specified"
    if years is None:
        return "Unknown"
    if years >= required:
        return "Good"
    return "Partial" if years >= 0.6 * required else "Low"


def apply_guardrails(score: float, resume: dict, job: dict):
    """Final recommendation. The model's score is never changed; a "Shortlist" is only
    downgraded to "Review" when the hard evidence contradicts it. On development data,
    such shortlists were correct clearly less often than the others (see README)."""
    decision = recommendation(score)
    if decision != "Shortlist":
        return decision, None
    required, years = job["required_skills"], resume["experience_years"]
    if required and not required & resume["skills"]:
        return "Review", "Downgraded to Review: none of the required skills were found."
    if _experience_match(years, job["experience_years"]) == "Low":
        return "Review", "Downgraded to Review: less than 60% of the required experience."
    return decision, None


def score_pairs(resumes: list, jds: list, version: str | None = None) -> np.ndarray:
    """Fast batch scoring (0-1) used by evaluation and ranking."""
    bundle = load_model(version)
    x = bundle["pipeline"].named_steps["features"].transform(pd.DataFrame({"resume": resumes, "jd": jds}))
    return np.clip(bundle["pipeline"].named_steps["model"].predict(x[bundle["columns"]]), 0, 1)


SCORE_MEANING = ("0-100 = how closely the resume resembles resumes that were labelled good matches for "
                 "similar jobs (model estimate, not a probability or a hiring decision). "
                 ">=60 Suitable, 35-60 Partially Suitable, <35 Unsuitable. Suitable is downgraded to "
                 "Partially Suitable when no required skill is found or experience is below 60% of the requirement.")


@lru_cache(maxsize=1)
def _top_features(n: int = 3) -> list:
    """Global (not per-prediction) drivers, read from the permutation-importance report."""
    try:
        return pd.read_csv(ROOT / "reports" / "feature_importance.csv", index_col=0).iloc[:, 0] \
                 .sort_values(ascending=False).index[:n].tolist()
    except Exception:
        return []


def _assess(resume: dict, job: dict, matched: list, missing: list) -> dict:
    """Separates CONFIRMED mismatches (the resume states a value that falls short) from MISSING
    INFORMATION (the resume does not say, so nothing can be concluded) and from skills that are
    simply not evidenced (absence of a keyword is not proof of absence of the skill)."""
    years, need = resume["experience_years"], job["experience_years"]
    have_ed, need_ed = resume["education_level"], job["education_level"]
    if need is None:
        exp = {"status": "not_required", "detail": "The job states no experience requirement."}
    elif years is None:
        exp = {"status": "information_missing", "detail": f"Job needs {need}+ years; no years found in the resume."}
    elif years >= need:
        exp = {"status": "met", "detail": f"{years} years found, {need}+ required."}
    else:
        exp = {"status": "confirmed_mismatch", "detail": f"{years} years stated, {need}+ required."}
    if need_ed == 0:
        qual = {"status": "not_required", "detail": "The job states no degree requirement."}
    elif have_ed == 0:
        qual = {"status": "information_missing",
                "detail": f"Job asks for {EDUCATION_LEVELS[need_ed]}; no degree found in the resume."}
    elif have_ed >= need_ed:
        qual = {"status": "met", "detail": f"{EDUCATION_LEVELS[have_ed]} found, {EDUCATION_LEVELS[need_ed]} required."}
    else:
        qual = {"status": "confirmed_mismatch",
                "detail": f"{EDUCATION_LEVELS[have_ed]} found, {EDUCATION_LEVELS[need_ed]} required."}
    skill_status = "not_evidenced" if resume["skills"] else "information_missing"
    reqs = [{"type": "skill", "requirement": m, "status": skill_status} for m in missing]
    if exp["status"] in ("confirmed_mismatch", "information_missing"):
        reqs.append({"type": "experience", "requirement": f"{need}+ years", "status": exp["status"]})
    if qual["status"] in ("confirmed_mismatch", "information_missing"):
        reqs.append({"type": "qualification", "requirement": EDUCATION_LEVELS[need_ed], "status": qual["status"]})
    return {"experience": exp, "qualification": qual, "missing_requirements": reqs}


def _explain(score, suitability, matched, missing, exp, qual, drivers, reason) -> str:
    parts = [f"Score {score} -> {suitability}."]
    n = len(matched) + len(missing)
    if n:
        parts.append(f"{len(matched)} of {n} required skills found in the resume"
                     + (f"; not found: {', '.join(missing[:5])}." if missing else "."))
    parts.append(f"Experience: {exp['detail']} Qualification: {qual['detail']}")
    if drivers:
        parts.append("Largest model drivers overall: " + ", ".join(drivers) + ".")
    if reason:
        parts.append(reason)
    parts.append("'Not found' means the keyword was absent from the resume, not that the candidate lacks the skill.")
    return " ".join(parts)


def predict(resume_data, job_description, version: str | None = None) -> dict:
    """Score one resume against one job description.

    Both arguments accept plain text, a `pathlib.Path` to a PDF/TXT file, or {"text": ...}.
    """
    resume_text = _as_text(resume_data, "resume")
    jd_text = _as_text(job_description, "job description")
    resume, job = parse_resume(resume_text, None), parse_jd(jd_text)
    score = float(score_pairs([resume_text], [jd_text], version)[0])

    required, preferred, have = job["required_skills"], job["preferred_skills"], resume["skills"]
    matched, missing = sorted(required & have), sorted(required - have)
    years, need_years = resume["experience_years"], job["experience_years"]

    warnings = []
    if not required:
        warnings.append("No known skills were detected in the job description; treat the score with caution.")
    elif len(required) < 3:
        warnings.append("Very few skills were detected in the job description.")
    if not have:
        warnings.append("No known skills were detected in the resume.")
    decision, reason = apply_guardrails(score, resume, job)
    if reason:
        warnings.append(reason)
    if required and not matched and score >= 0.35:
        warnings.append("The score is not supported by any matching skill. Please review manually.")
    if years is None:
        warnings.append("Years of experience could not be found in the resume.")
    elif need_years is not None and years - need_years >= 6:
        warnings.append("The candidate has far more experience than requested.")
    if not resume["has_experience_section"]:
        warnings.append("No standard 'Experience' heading found; parsing may be incomplete.")

    assess = _assess(resume, job, matched, missing)
    suitability = SUITABILITY[decision]
    bundle = load_model(version)
    drivers = _top_features()
    explanation = _explain(round(100 * score, 1), suitability, matched, missing,
                           assess["experience"], assess["qualification"], drivers, reason)
    return {
        "match_score": round(100 * score, 1),
        "suitability": suitability,
        "score_meaning": SCORE_MEANING,
        "missing_mandatory_requirements": assess["missing_requirements"],
        "experience_assessment": assess["experience"],
        "qualification_assessment": assess["qualification"],
        "explanation": explanation,
        "skills_match": f"{len(matched)}/{len(required)}" if required else "N/A",
        "experience_match": _experience_match(years, need_years),
        "missing_skills": missing,
        "recommendation": decision,
        "matched_skills": matched,
        "preferred_skills_matched": sorted(preferred & have),
        "preferred_skills_missing": sorted(preferred - have),
        "candidate": {
            "skills": sorted(have),
            "experience_years": years,
            "experience_source": resume["experience_source"],
            "education": EDUCATION_LEVELS[resume["education_level"]],
            "education_detail": resume["education"],
            "certifications": list(resume["certifications"]),
        },
        "job": {
            "title": job["title"] or "Not detected",
            "required_experience_years": need_years,
            "required_education": EDUCATION_LEVELS[job["education_level"]],
            "seniority": SENIORITY_NAMES.get(job["seniority"], "Not detected"),
        },
        "warnings": warnings,
        "model_version": load_model(version).get("version"),
    }
