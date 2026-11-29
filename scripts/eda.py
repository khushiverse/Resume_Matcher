"""Data-quality report and exploratory analysis. Writes reports/eda_numbers.json and figures.

Relationships between inputs and the label are studied on the development split only, so the
test data does not influence design decisions.
"""
import json
from collections import Counter

import _bootstrap  # noqa: F401
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from matcher.config import FIGURES, REPORTS, TRAIN_AS_OF
from matcher.data import dev_test_split, load_pairs, validate_and_clean
from matcher.features import PairFeaturizer

ORDER = ["weak", "hard_negative", "partial", "good", "strong"]
BLUE, ORANGE = "#2a6fbb", "#d9822b"


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIGURES / name, dpi=130)
    plt.close(fig)


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    raw_train, raw_ext = load_pairs("train"), load_pairs("external")
    train, q_train = validate_and_clean(raw_train)
    ext, q_ext = validate_and_clean(raw_ext)
    dev, test, g_dev, g_test = dev_test_split(train)
    out = {"quality": {"train_file": q_train, "external_file": q_ext},
           "sizes": {"development": len(dev), "holdout_test": len(test), "external_test": len(ext),
                     "dev_job_groups": int(len(set(g_dev))), "test_job_groups": int(len(set(g_test)))},
           "unique_jobs": {"train": int(train.jd.nunique()), "external": int(ext.jd.nunique())},
           "unique_resumes": {"train": int(train.resume.nunique()), "external": int(ext.resume.nunique())},
           "overlap_train_external": {"jobs": len(set(train.jd) & set(ext.jd)),
                                      "resumes": len(set(train.resume) & set(ext.resume))},
           "markdown_escape_jds": int(train.jd.str.contains(r"\\[+\-&#]").sum()),
           "placeholder_jds": int(train.jd.str.contains(r"\[Company\]").sum())}

    feats = PairFeaturizer(as_of=TRAIN_AS_OF).fit(dev).transform(dev)
    d = pd.concat([dev[["score", "match_type", "industry"]], feats], axis=1)

    # 1. label distribution
    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.hist(dev.score, bins=30, color=BLUE)
    for x in (0.35, 0.60):
        ax.axvline(x, color=ORANGE, ls="--")
    ax.set(title="Match score distribution (development data)", xlabel="score", ylabel="pairs")
    save(fig, "01_score_distribution.png")
    out["score_by_type"] = d.groupby("match_type").score.agg(["count", "min", "mean", "max"]).loc[ORDER].round(3).to_dict("index")

    # 2 & 3. skills / lexical similarity by class
    for name, col, title in [("02_skill_coverage.png", "skill_coverage", "Required-skill coverage by match type"),
                             ("03_tfidf_similarity.png", "tfidf_cosine", "TF-IDF cosine similarity by match type")]:
        fig, ax = plt.subplots(figsize=(7, 3.5))
        ax.boxplot([d.loc[d.match_type == t, col] for t in ORDER], tick_labels=ORDER)
        ax.set(title=title, ylabel=col)
        save(fig, name)
        out[col + "_by_type"] = d.groupby("match_type")[col].median().loc[ORDER].round(3).to_dict()

    # 4. resume length shift
    lengths = {"train file": raw_train.resume.str.split().str.len(), "external file": raw_ext.resume.str.split().str.len()}
    fig, ax = plt.subplots(figsize=(7, 3.5))
    for (label, v), color in zip(lengths.items(), (BLUE, ORANGE)):
        ax.hist(v, bins=range(50, 450, 15), alpha=0.65, label=label, color=color, density=True)
    ax.legend()
    ax.set(title="Resume length differs between the two files", xlabel="words", ylabel="density")
    save(fig, "04_resume_length.png")
    out["resume_words_median"] = {k: float(v.median()) for k, v in lengths.items()}
    out["resume_words_by_source"] = raw_train.groupby("source").resume.apply(lambda s: float(s.str.split().str.len().median())).to_dict()
    out["jd_words"] = raw_train.drop_duplicates("jd").jd.str.split().str.len().describe().round(0).to_dict()

    # 5. feature correlation with the score
    corr = feats.corrwith(dev.score, method="spearman").dropna().sort_values()
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.barh(corr.index, corr.values, color=[BLUE if v > 0 else ORANGE for v in corr.values])
    ax.set(title="Spearman correlation of each feature with the score", xlabel="correlation")
    save(fig, "05_feature_correlation.png")
    out["feature_correlation"] = corr.round(3).to_dict()

    # 6. experience
    known = d[d.years_unknown == 0]
    bins = pd.cut(known.experience_gap, [-16, -4, -1.01, 1, 4, 16], labels=["4+ short", "1-4 short", "about equal", "1-4 extra", "4+ extra"])
    exp = known.groupby(bins, observed=False).score.agg(["mean", "count"])
    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.bar(exp.index.astype(str), exp["mean"], color=BLUE)
    ax.set(title="Average score by (candidate years - required years)", ylabel="mean score")
    save(fig, "06_experience_gap.png")
    out["experience_gap"] = exp.round(3).to_dict("index")

    # 7. industries and skills
    ind = d.groupby("industry").agg(pairs=("score", "size"), mean_score=("score", "mean"),
                                    mean_jd_skills=("jd_skill_count", "mean"),
                                    mean_coverage=("skill_coverage", "mean")).sort_values("mean_jd_skills")
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.barh(ind.index, ind.mean_jd_skills, color=BLUE)
    ax.set(title="Skills detected per job description, by industry", xlabel="mean required skills found")
    save(fig, "07_skills_by_industry.png")
    out["industry"] = ind.round(3).to_dict("index")

    from matcher.parsing import parse_jd
    jobs = [parse_jd(t) for t in dev.jd.unique()]
    top = Counter(s for j in jobs for s in j["required_skills"]).most_common(15)
    out["top_required_skills"] = top
    out["jd_field_missing"] = {k: round(float(np.mean([not j[k] for j in jobs])), 3)
                               for k in ("title", "required_skills", "education_level")}
    out["jd_field_missing"]["experience_years"] = round(float(np.mean([j["experience_years"] is None for j in jobs])), 3)

    # possible label noise: rated good/strong although not one required skill is shared
    high = d.score >= 0.60
    suspicious = high & (d.skill_coverage == 0)
    out["possible_label_noise"] = {
        "good_or_strong_pairs": int(high.sum()), "with_zero_shared_skills": int(suspicious.sum()),
        "by_industry": d[suspicious].industry.value_counts().head(5).to_dict(),
        "examples_dev_row": [int(i) for i in d[suspicious].sort_values("tfidf_cosine").index[:5]]}

    # hard negatives vs partial on word overlap
    out["hard_negative_above_partial_median_tfidf"] = round(float(
        (d.loc[d.match_type == "hard_negative", "tfidf_cosine"] > d.loc[d.match_type == "partial", "tfidf_cosine"].median()).mean()), 3)

    (REPORTS / "eda_numbers.json").write_text(json.dumps(out, indent=2, default=float))
    print(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
