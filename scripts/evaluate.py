"""Evaluation of the saved models: uncertainty, per-category performance, generalization,
robustness probes, parsing coverage and the worst errors.

Run after train.py. Writes reports/evaluation_numbers.json, figures and error_candidates.md.
"""
import json
import re

import _bootstrap  # noqa: F401
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix, roc_auc_score

from matcher.augment import unrelated
from matcher.config import DATA_RAW, FIGURES, REPORTS, SEED, SHORTLIST_AT, recommendation
from matcher.data import load_pairs
from matcher.metrics import decision_metrics, regression_metrics
from matcher.parsing import (_STATED, clean_text, parse_jd, parse_resume, split_resume,
                             years_from_dates)
from matcher.predict import apply_guardrails, load_model, score_pairs
from matcher.skills import extract_skills

LABELS = ["Shortlist", "Review", "Not Shortlisted"]
MODELS = {"baseline": "baseline", "v1.0.0": "predicted_v1_0", "v1.1.0": "predicted"}
REAL_CATEGORIES = {
    "Cybersecurity": ["Network Security Engineer"], "Data Science / ML / AI": ["Data Science"],
    "Design / UX / Creative": ["Designing", "Web Designing", "Arts"], "DevOps / Infrastructure": ["DevOps"],
    "Education / EdTech": ["Education"], "Finance / Banking": ["Finance", "Accountant", "Banking"],
    "Healthcare / Biotech": ["Health and Fitness"], "Human Resources": ["Human Resources"],
    "Legal / Compliance": ["Advocate"], "Manufacturing / Operations": ["Operations Manager", "Mechanical Engineer"],
    "Marketing / Growth": ["Digital Media", "Public Relations"], "Sales / Business Development": ["Sales"],
    "Software Engineering / Tech": ["Java Developer", "Python Developer", "DotNet Developer", "React Developer"],
}


def bootstrap(df, groups, n=2000):
    """95% intervals, resampling whole jobs (pairs of the same job are not independent)."""
    rng = np.random.RandomState(SEED)
    index = [np.flatnonzero(groups == g) for g in np.unique(groups)]
    y = df.score.to_numpy()
    errors = {m: np.abs(df[c].to_numpy() - y) for m, c in MODELS.items()}
    samples = [np.concatenate([index[i] for i in rng.randint(len(index), size=len(index))]) for _ in range(n)]
    interval = lambda v: [round(float(q), 3) for q in np.percentile(v, [2.5, 97.5])]
    out = {m: {"MAE": round(float(e.mean()), 3), "MAE_95ci": interval([e[s].mean() for s in samples])}
           for m, e in errors.items()}
    for m in ("baseline", "v1.0.0"):
        diff = [errors["v1.1.0"][s].mean() - errors[m][s].mean() for s in samples]
        out[f"v1.1.0_minus_{m}_MAE_95ci"] = interval(diff)
    return out


def guarded(df):
    return [apply_guardrails(s, parse_resume(r, None), parse_jd(j))[0]
            for s, r, j in zip(df.predicted, df.resume, df.jd)]


def guardrail_effect(df):
    truth = df.score >= SHORTLIST_AT
    out = {}
    for name, decision in (("model_only", [recommendation(p) for p in df.predicted]),
                           ("with_guardrails", guarded(df))):
        pred = np.array(decision) == "Shortlist"
        precision = float((truth & pred).sum() / max(pred.sum(), 1))
        recall = float((truth & pred).sum() / truth.sum())
        out[name] = {"shortlisted": int(pred.sum()), "precision": round(precision, 3), "recall": round(recall, 3),
                     "accuracy_3class": round(float(np.mean(np.array(decision) == [recommendation(s) for s in df.score])), 3)}
    return out


def confusion_figure(sets):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, (name, df) in zip(axes, sets.items()):
        cm = confusion_matrix([recommendation(s) for s in df.score], guarded(df), labels=LABELS)
        ConfusionMatrixDisplay(cm, display_labels=["Shortlist", "Review", "Not"]).plot(ax=ax, cmap="Blues", colorbar=False)
        ax.set_title(f"{name} test (v1.1.0 with guardrails)")
    fig.tight_layout(); fig.savefig(FIGURES / "10_confusion_matrices.png", dpi=130); plt.close(fig)


def scatter_figure(sets):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    for ax, (name, df) in zip(axes, sets.items()):
        ax.scatter(df.score, df.predicted, s=12, alpha=0.6, color="#2a6fbb")
        ax.plot([0, 1], [0, 1], "k--", lw=1)
        for v in (0.35, 0.6):
            ax.axhline(v, color="grey", lw=0.5); ax.axvline(v, color="grey", lw=0.5)
        ax.set(title=f"{name} test", xlabel="true score", ylabel="predicted", xlim=(0, 1), ylim=(0, 1))
    fig.tight_layout(); fig.savefig(FIGURES / "11_predicted_vs_true.png", dpi=130); plt.close(fig)


def perturbations(df):
    """Change one thing in a resume and check that the score moves sensibly."""
    base = score_pairs(list(df.resume), list(df.jd))
    out = {}

    def report(name, resumes, mask):
        mask = np.array(mask)
        delta = score_pairs([r for r, m in zip(resumes, mask) if m], list(df.jd[mask])) - base[mask]
        out[name] = {"pairs": int(mask.sum()), "mean_change": round(float(delta.mean()), 4),
                     "went_up": round(float((delta > 0.005).mean()), 3),
                     "went_down": round(float((delta < -0.005).mean()), 3),
                     "max_abs_change": round(float(np.abs(delta).max()), 4)}

    jobs = [parse_jd(j) for j in df.jd]
    parsed = [parse_resume(r, None) for r in df.resume]
    missing = [sorted(j["required_skills"] - r["skills"]) for r, j in zip(parsed, jobs)]
    added = [r + "\n\nADDITIONAL SKILLS\n" + ", ".join(m) for r, m in zip(df.resume, missing)]
    report("add_all_missing_skills", added, [bool(m) for m in missing])

    removed = []
    for r, p, j in zip(df.resume, parsed, jobs):
        for skill in sorted(p["skills"] & j["required_skills"], key=lambda s: (-len(s), s)):
            r = re.sub(r"(?i)(?<![A-Za-z0-9])" + re.escape(skill) + r"(?![A-Za-z0-9+#])", "", r)
        removed.append(r)
    report("remove_matched_skills", removed,
           [bool(p["skills"] & j["required_skills"]) for p, j in zip(parsed, jobs)])

    swap = lambda name: [name + "\n" + "\n".join(r.split("\n")[1:]) for r in df.resume]
    everyone = [True] * len(df)
    report("name_changed_to_Priya_Sharma", swap("Priya Sharma"), everyone)
    report("name_changed_to_John_Miller", swap("John Miller"), everyone)
    report("name_changed_to_Mohammed_Khan", swap("Mohammed Khan"), everyone)
    report("hobby_line_added", [r + "\n\nINTERESTS\nCricket, cooking, travel" for r in df.resume], everyone)

    # Adversarial: an unrelated resume that copies the job's skill list.
    rng = np.random.RandomState(SEED)
    industry = df.industry.to_numpy()
    others = [rng.choice([k for k in range(len(df)) if unrelated(industry[k], industry[i])]) for i in range(len(df))]
    honest = [df.resume.iat[k] for k in others]
    stuffed = [r + "\n\nSKILLS\n" + ", ".join(sorted(j["required_skills"])) for r, j in zip(honest, jobs)]
    s_honest, s_stuffed = score_pairs(honest, list(df.jd)), score_pairs(stuffed, list(df.jd))
    out["keyword_stuffing_by_unrelated_candidate"] = {
        "pairs": len(df), "mean_score_before": round(float(s_honest.mean()), 3),
        "mean_score_after": round(float(s_stuffed.mean()), 3),
        "shortlisted_before": round(float((s_honest >= SHORTLIST_AT).mean()), 3),
        "shortlisted_after": round(float((s_stuffed >= SHORTLIST_AT).mean()), 3)}
    return out


def parsing_checks(df):
    """Automatic checks on unseen resumes (no hand-made ground truth exists)."""
    listed, recognised, unknown = 0, 0, {}
    for text in df.resume:
        section = split_resume(clean_text(text)).get("skills", "")
        for line in section.split("\n"):
            for item in re.split(r"[,;|•]", re.sub(r"^[^:,]{0,30}:", "", line)):
                item = item.strip(" .")
                if item:
                    listed += 1
                    if extract_skills(f"SKILLS: {item},", include_soft=True):
                        recognised += 1
                    else:
                        unknown[item] = unknown.get(item, 0) + 1
    both = []
    for text in df.resume:
        s = split_resume(clean_text(text))
        stated = _STATED.search(s.get("summary", ""))
        computed = years_from_dates(s.get("experience", ""), (2026, 1))
        if stated and computed:
            both.append(abs((int(stated[1]) + int(stated[2] or stated[1])) / 2 - computed))
    jobs = [parse_jd(t) for t in df.jd.unique()]
    return {"listed_skill_items": listed, "recognised_share": round(recognised / listed, 3),
            "most_common_unrecognised": sorted(unknown.items(), key=lambda kv: -kv[1])[:15],
            "experience_stated_vs_dates": {"resumes": len(both), "mean_abs_diff_years": round(float(np.mean(both)), 2),
                                           "within_1_year": round(float(np.mean(np.array(both) <= 1)), 3)},
            "jd_share_not_detected": {
                "title": round(float(np.mean([not j["title"] for j in jobs])), 3),
                "experience_years": round(float(np.mean([j["experience_years"] is None for j in jobs])), 3),
                "required_skills": round(float(np.mean([not j["required_skills"] for j in jobs])), 3)}}


def real_resume_test(external, per_job=20):
    """Real resumes (never used in training) against unseen jobs. Proxy question: does a
    resume from the job's own profession score above a resume from an unrelated one?"""
    path = DATA_RAW / "real_resumes.csv"
    if not path.exists():
        print("Skipping real-resume test: run scripts/download_data.py first.")
        return None
    real = pd.read_csv(path).drop_duplicates("Text")
    real = real[real.Text.str.split().str.len().between(80, 2000)].reset_index(drop=True)
    to_industry = {c: ind for ind, cats in REAL_CATEGORIES.items() for c in cats}
    real["industry"] = real.Category.map(to_industry)
    real = real.dropna(subset=["industry"]).reset_index(drop=True)
    rng = np.random.RandomState(SEED)
    rows = []
    jobs = external[["jd", "industry"]].drop_duplicates("jd")
    for job_id, (jd, industry) in enumerate(jobs.itertuples(index=False)):
        if industry not in REAL_CATEGORIES:
            continue
        same = np.flatnonzero(real.industry == industry)
        other = np.flatnonzero([unrelated(i, industry) for i in real.industry])
        for label, pool in ((1, same), (0, other)):
            for k in rng.choice(pool, min(per_job, len(pool)), replace=False):
                rows.append((job_id, industry, jd, real.Text.iat[k], label))
    t = pd.DataFrame(rows, columns=["job", "industry", "jd", "resume", "same"])
    featurizer = load_model()["pipeline"].named_steps["features"]
    t["baseline"] = featurizer.transform(t)["tfidf_cosine"].to_numpy()
    for version in ("v1.0.0", "v1.1.0"):
        t[version] = score_pairs(list(t.resume), list(t.jd), version)
    out = {"jobs": int(t.job.nunique()), "pairs": len(t), "unique_real_resumes": int(t.resume.nunique())}
    for m in ("baseline", "v1.0.0", "v1.1.0"):
        per_job_auc = t.groupby("job")[["same", m]].apply(lambda g: roc_auc_score(g.same, g[m]))
        top5 = t.sort_values(m, ascending=False).groupby("job").head(5).same.mean()
        out[m] = {"mean_AUC_per_job": round(float(per_job_auc.mean()), 3), "precision_at_5": round(float(top5), 3)}
        if m != "baseline":
            out[m]["shortlist_rate_same"] = round(float((t[t.same == 1][m] >= SHORTLIST_AT).mean()), 3)
            out[m]["shortlist_rate_unrelated"] = round(float((t[t.same == 0][m] >= SHORTLIST_AT).mean()), 3)
    final = np.array(guarded(t.assign(predicted=t["v1.1.0"]))) == "Shortlist"
    out["v1.1.0_with_guardrails"] = {"shortlist_rate_same": round(float(final[t.same == 1].mean()), 3),
                                     "shortlist_rate_unrelated": round(float(final[t.same == 0].mean()), 3)}
    out["by_industry_v1.1.0_AUC"] = t.groupby("industry")[["same", "v1.1.0"]].apply(
        lambda g: round(float(roc_auc_score(g.same, g["v1.1.0"])), 3)).to_dict()
    return out


def write_error_candidates(sets, k=8):
    lines = ["# Largest errors of model v1.1.0 (generated by evaluate.py)\n"]
    columns = ["skill_coverage", "missing_skill_count", "tfidf_cosine", "experience_gap", "seniority_diff"]
    for name, df in sets.items():
        d = df.assign(error=df.predicted - df.score)
        picks = pd.concat([d.nlargest(k // 2, "error"), d.nsmallest(k // 2, "error")])
        for i, row in picks.iterrows():
            resume, job = parse_resume(row.resume, None), parse_jd(row.jd)
            lines += [f"## {name} row {i}: true {row.score:.2f} ({row.match_type}), predicted {row.predicted:.2f}",
                      f"- industry: {row.industry}; detected job title: {job['title']!r}",
                      f"- latest resume title: {resume['latest_title']!r}; years: {resume['experience_years']} vs required {job['experience_years']}",
                      f"- matched: {sorted(job['required_skills'] & resume['skills'])}",
                      f"- missing: {sorted(job['required_skills'] - resume['skills'])}",
                      "- features: " + ", ".join(f"{c}={row[c]:.3f}" for c in columns), ""]
    (REPORTS / "error_candidates.md").write_text("\n".join(lines))


def main():
    sets = {name: pd.read_csv(REPORTS / f"predictions_{name}.csv") for name in ("holdout", "external")}
    sets["external"]["industry"] = load_pairs("external").industry
    out = {}
    for name, df in sets.items():
        groups = pd.factorize(df.jd)[0]
        out[name] = {"bootstrap": bootstrap(df, groups), "guardrails": guardrail_effect(df),
                     "by_match_type": df.assign(e=(df.predicted - df.score).abs(), bias=df.predicted - df.score)
                     .groupby("match_type")[["e", "bias"]].mean().round(3).to_dict("index"),
                     "perturbations": perturbations(df)}
    pooled = pd.concat(sets.values(), ignore_index=True)
    by_industry = {}
    for industry, g in pooled.groupby("industry"):
        m = {**regression_metrics(g.score, g.predicted), **decision_metrics(g.score, g.predicted)}
        by_industry[industry] = {"pairs": len(g), "MAE": m["MAE"], "Spearman": m["Spearman"],
                                 "Accuracy_3class": m["Accuracy_3class"], "Shortlist_F1": m["Shortlist_F1"]}
    table = pd.DataFrame(by_industry).T.sort_values("MAE")
    table.round(3).to_csv(REPORTS / "performance_by_industry.csv", index_label="industry")
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.barh(table.index, table.MAE, color="#2a6fbb")
    ax.set(title="v1.1.0 error by industry (both test sets pooled)", xlabel="mean absolute error")
    fig.tight_layout(); fig.savefig(FIGURES / "12_error_by_industry.png", dpi=130); plt.close(fig)
    confusion_figure(sets)
    scatter_figure(sets)
    external = load_pairs("external")
    out["parsing"] = parsing_checks(pd.concat([sets["holdout"][["resume", "jd"]], external[["resume", "jd"]]]))
    out["real_resumes"] = real_resume_test(external)
    write_error_candidates(sets)
    (REPORTS / "evaluation_numbers.json").write_text(json.dumps(out, indent=2, default=float))
    print(json.dumps(out, indent=1, default=float))
    print(table.round(3).to_string())


if __name__ == "__main__":
    main()
