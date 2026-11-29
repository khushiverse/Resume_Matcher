"""Turn (resume, job description) pairs into numbers a model can learn from.

Design rule: every feature describes the *relationship* between the two documents (plus a
few facts about the job). Nothing describes the resume alone - e.g. resume length - because
in this partly synthetic dataset such features could let a model guess the label from
writing style instead of fit.
"""
from functools import lru_cache

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

from .config import SEED
from .parsing import parse_jd, parse_resume

FEATURE_GROUPS = {
    "lexical": ["tfidf_cosine", "tfidf_cosine_required", "char_cosine", "title_char_cosine"],
    "semantic": ["lsa_cosine", "vector_cosine", "title_vector_cosine"],
    "skills": ["skill_coverage", "preferred_coverage", "weighted_skill_coverage",
               "matched_skill_count", "missing_skill_count", "jd_skill_count", "skill_jaccard"],
    "experience": ["experience_ratio", "experience_gap", "required_years", "years_unknown",
                   "seniority_diff", "seniority_abs_diff"],
    "education": ["education_meets", "education_gap", "field_overlap", "certification_overlap"],
}
FEATURE_NAMES = [name for group in FEATURE_GROUPS.values() for name in group]


@lru_cache(maxsize=1)
def _spacy_model():
    import spacy
    return spacy.load("en_core_web_md", disable=["parser", "tagger", "ner", "lemmatizer", "attribute_ruler"])


@lru_cache(maxsize=40000)
def _word_vector(text: str):
    """Average of pretrained GloVe-style word vectors (stop words ignored), unit length."""
    doc = _spacy_model().make_doc(text[:100000])
    vectors = [t.vector for t in doc if t.is_alpha and not t.is_stop and t.has_vector]
    if not vectors:
        return None
    mean = np.mean(vectors, axis=0)
    return mean / (np.linalg.norm(mean) or 1.0)


def _vector_cosine(a: str, b: str) -> float:
    va, vb = _word_vector(a), _word_vector(b)
    return float(va @ vb) if va is not None and vb is not None else 0.0


def _rowwise_cosine(a, b) -> np.ndarray:
    a_norm = np.sqrt(np.asarray(a.multiply(a).sum(axis=1)).ravel()) if hasattr(a, "multiply") else np.linalg.norm(a, axis=1)
    b_norm = np.sqrt(np.asarray(b.multiply(b).sum(axis=1)).ravel()) if hasattr(b, "multiply") else np.linalg.norm(b, axis=1)
    dot = np.asarray(a.multiply(b).sum(axis=1)).ravel() if hasattr(a, "multiply") else (a * b).sum(axis=1)
    return dot / np.maximum(a_norm * b_norm, 1e-12)


class PairFeaturizer(BaseEstimator, TransformerMixin):
    """scikit-learn transformer: DataFrame with `resume` and `jd` columns -> feature table.

    `fit` learns vocabulary, IDF weights and LSA topics from the training texts only, so
    that cross-validation does not leak information from validation folds.
    """

    def __init__(self, groups=tuple(FEATURE_GROUPS), as_of=None, lsa_components=100):
        self.groups = groups
        self.as_of = as_of
        self.lsa_components = lsa_components

    def _parse(self, X):
        resumes = [parse_resume(t, self.as_of) for t in X["resume"]]
        jobs = [parse_jd(t) for t in X["jd"]]
        return resumes, jobs

    def fit(self, X, y=None):
        resumes, jobs = self._parse(X)
        corpus = list(dict.fromkeys([r["text"] for r in resumes] + [j["text"] for j in jobs]))
        self.word_tfidf_ = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), min_df=2,
                                           sublinear_tf=True, max_features=40000).fit(corpus)
        self.char_tfidf_ = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3,
                                           sublinear_tf=True, max_features=40000).fit(corpus)
        matrix = self.word_tfidf_.transform(corpus)
        n = min(self.lsa_components, min(matrix.shape) - 1)
        self.lsa_ = TruncatedSVD(n_components=n, random_state=SEED).fit(matrix)
        # Rare skills in job descriptions (e.g. "FHIR") say more than common ones.
        unique_jobs = list({j["text"]: j for j in jobs}.values())
        counts = {}
        for job in unique_jobs:
            for skill in job["required_skills"]:
                counts[skill] = counts.get(skill, 0) + 1
        self.n_jobs_ = len(unique_jobs)
        self.skill_idf_ = {s: np.log((1 + self.n_jobs_) / (1 + c)) + 1 for s, c in counts.items()}
        return self

    def transform(self, X):
        resumes, jobs = self._parse(X)
        r_text = [r["text"] for r in resumes]
        j_text = [j["text"] for j in jobs]
        r_word, j_word = self.word_tfidf_.transform(r_text), self.word_tfidf_.transform(j_text)

        f = pd.DataFrame(index=range(len(resumes)))
        f["tfidf_cosine"] = _rowwise_cosine(r_word, j_word)
        f["tfidf_cosine_required"] = _rowwise_cosine(
            r_word, self.word_tfidf_.transform([j["required_text"] for j in jobs]))
        f["char_cosine"] = _rowwise_cosine(self.char_tfidf_.transform(r_text), self.char_tfidf_.transform(j_text))
        f["title_char_cosine"] = _rowwise_cosine(
            self.char_tfidf_.transform([r["all_titles"] for r in resumes]),
            self.char_tfidf_.transform([j["title"] for j in jobs]))
        f["lsa_cosine"] = _rowwise_cosine(self.lsa_.transform(r_word), self.lsa_.transform(j_word))
        if "semantic" in self.groups:
            f["vector_cosine"] = [_vector_cosine(a, b) for a, b in zip(r_text, j_text)]
            f["title_vector_cosine"] = [_vector_cosine(r["latest_title"], j["title"])
                                        for r, j in zip(resumes, jobs)]
        else:
            f["vector_cosine"] = f["title_vector_cosine"] = 0.0

        rows = [self._structured(r, j) for r, j in zip(resumes, jobs)]
        f = pd.concat([f, pd.DataFrame(rows)], axis=1)
        return f[self.get_feature_names_out()]

    def _structured(self, r, j) -> dict:
        have, need, nice = r["skills"], j["required_skills"], j["preferred_skills"]
        matched = need & have
        weight = lambda s: self.skill_idf_.get(s, np.log(1 + self.n_jobs_) + 1)
        coverage = len(matched) / len(need) if need else 0.0
        years, required = r["experience_years"], j["experience_years"]
        years_known = years is not None and required is not None
        if years_known:
            ratio = min(years / required, 2.0) if required else 1.0
            gap = float(np.clip(years - required, -15, 15))
        else:
            ratio, gap = 1.0, 0.0
        level_known = r["seniority"] is not None and j["seniority"] is not None
        diff = r["seniority"] - j["seniority"] if level_known else 0
        edu_need = j["education_level"]
        return {
            "skill_coverage": coverage,
            "preferred_coverage": len(nice & have) / len(nice) if nice else 0.0,
            "weighted_skill_coverage": (sum(map(weight, matched)) / sum(map(weight, need))) if need else 0.0,
            "matched_skill_count": len(matched),
            "missing_skill_count": len(need - have),
            "jd_skill_count": len(need),
            "skill_jaccard": len(matched) / len(have | need) if have | need else 0.0,
            "experience_ratio": ratio,
            "experience_gap": gap,
            "required_years": required if required is not None else -1,
            "years_unknown": int(not years_known),
            "seniority_diff": diff,
            "seniority_abs_diff": abs(diff),
            "education_meets": int(r["education_level"] >= edu_need),
            "education_gap": r["education_level"] - edu_need if edu_need else 0,
            "field_overlap": int(bool(r["fields"] & j["fields"])),
            "certification_overlap": len(set(r["certifications"]) & set(j["certifications"])),
        }

    def get_feature_names_out(self, input_features=None):
        return [n for g, names in FEATURE_GROUPS.items() if g in self.groups for n in names]
