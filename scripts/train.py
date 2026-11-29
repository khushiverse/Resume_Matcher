"""Train, tune and compare models; save the best one.

Protocol
  1. Hold out 20% of job descriptions (test set). They are not touched until step 5.
  2. 5-fold GroupKFold on the remaining development data: a job is never in both the
     training and validation part of a fold. Text vectorisers are re-fitted inside each fold.
  3. Every model/parameter combination is logged to reports/experiments.csv.
  4. The winner is chosen by cross-validated MAE only.
  5. The tuned models are refitted on all development data and scored on both test sets.
     The winner of this stage is saved as model v1.0.0.
  6. Robustness stage (v1.1.0), added after error analysis showed that v1.0.0 scored some
     cross-domain pairs highly: compare monotonic constraints and cross-domain negative
     sampling using development data only.
     Rule: among variants whose CV MAE is within 0.005 of the best, take the one that
     shortlists the fewest unrelated resumes in validation folds.
"""
import datetime as dt
import hashlib
import json
import platform

import _bootstrap  # noqa: F401
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import GroupKFold, ParameterGrid
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

import matcher
from matcher.augment import cross_domain_pairs
from matcher.config import (CV_FOLDS, DATA_RAW, FIGURES, MODEL_VERSION, REPORTS, ROOT,
                            SEED, SHORTLIST_AT, TRAIN_AS_OF)
from matcher.data import dev_test_split, load_pairs, validate_and_clean
from matcher.features import FEATURE_GROUPS, FEATURE_NAMES, PairFeaturizer
from matcher.metrics import all_metrics, regression_metrics

TFIDF_ONLY = ["tfidf_cosine"]
V1 = "v1.0.0"

# Direction each feature is allowed to push the score (+1 up only, -1 down only, 0 free).
MONOTONE = {
    **{f: 1 for f in ["tfidf_cosine", "tfidf_cosine_required", "char_cosine", "title_char_cosine",
                      "lsa_cosine", "vector_cosine", "title_vector_cosine", "skill_coverage",
                      "preferred_coverage", "weighted_skill_coverage", "matched_skill_count",
                      "skill_jaccard", "field_overlap", "certification_overlap", "education_meets"]},
    "missing_skill_count": -1, "seniority_abs_diff": -1,
}

# name -> (constructor, parameter grid, feature columns)
MODELS = {
    "Mean predictor (sanity floor)": (lambda **p: DummyRegressor(), {}, TFIDF_ONLY),
    "Baseline: TF-IDF cosine": (lambda **p: LinearRegression(), {}, TFIDF_ONLY),
    "Ridge regression": (
        lambda **p: make_pipeline(StandardScaler(), Ridge(**p)),
        {"alpha": [0.1, 1, 3, 10, 30, 100]}, FEATURE_NAMES),
    "SVR (RBF kernel)": (
        lambda **p: make_pipeline(StandardScaler(), SVR(**p)),
        {"C": [0.1, 0.3, 1, 3], "gamma": [0.01, 0.03, 0.1], "epsilon": [0.05, 0.1]}, FEATURE_NAMES),
    "Random forest": (
        lambda **p: RandomForestRegressor(n_estimators=300, random_state=SEED, n_jobs=-1, **p),
        {"max_depth": [4, 6, None], "min_samples_leaf": [2, 5, 10], "max_features": [0.3, 0.6]}, FEATURE_NAMES),
    "Gradient boosting": (
        lambda **p: HistGradientBoostingRegressor(random_state=SEED, early_stopping=False, **p),
        {"learning_rate": [0.02, 0.05], "max_iter": [150, 300], "max_depth": [2, 3],
         "min_samples_leaf": [10, 30], "l2_regularization": [0.0, 1.0]}, FEATURE_NAMES),
}


featurizers = []   # (fitted featurizer, train index, validation index) for each fold


def robustness_stage(dev, folds, params, run_id, data_hash):
    """Compare v1.0.0 against monotonic constraints and cross-domain negatives (CV only)."""
    results = []
    for monotone in (False, True):
        for share in (0.0, 0.15, 0.30):
            extra = {"monotonic_cst": [MONOTONE.get(f, 0) for f in FEATURE_NAMES]} if monotone else {}
            maes, train_maes, false_rate = [], [], []
            for k, ((x_tr, y_tr, x_va, y_va, _), (feat, tr, va)) in enumerate(zip(folds, featurizers)):
                x, y = x_tr, y_tr
                if share:
                    neg = cross_domain_pairs(dev.iloc[tr], int(share * len(tr)), SEED + k)
                    x = pd.concat([x_tr, feat.transform(neg)], ignore_index=True)
                    y = np.concatenate([y_tr, neg.score])
                model = HistGradientBoostingRegressor(random_state=SEED, early_stopping=False,
                                                      **params, **extra).fit(x[FEATURE_NAMES], y)
                maes.append(np.abs(np.clip(model.predict(x_va[FEATURE_NAMES]), 0, 1) - y_va).mean())
                train_maes.append(np.abs(model.predict(x_tr[FEATURE_NAMES]) - y_tr).mean())
                probe = cross_domain_pairs(dev.iloc[va], 300, 1000 + k)   # unrelated pairs, unseen jobs
                false_rate.append((model.predict(feat.transform(probe)[FEATURE_NAMES]) >= SHORTLIST_AT).mean())
            results.append({"monotonic": monotone, "negative_share": share, "cv_MAE": np.mean(maes),
                            "cv_MAE_std": np.std(maes), "train_MAE": np.mean(train_maes),
                            "unrelated_shortlisted": np.mean(false_rate)})
    table = pd.DataFrame(results)
    table.to_csv(REPORTS / "robustness_cv.csv", index=False)
    log = [{"run_id": run_id, "data_sha": data_hash, "model": "Gradient boosting [robustness]",
            "params": json.dumps({**params, "monotonic": bool(r["monotonic"]), "negative_share": r["negative_share"]}),
            "n_features": len(FEATURE_NAMES), "cv_MAE": r["cv_MAE"], "cv_MAE_std": r["cv_MAE_std"],
            "train_MAE": r["train_MAE"]} for r in results]
    path = REPORTS / "experiments.csv"
    columns = pd.read_csv(path, nrows=0).columns
    pd.DataFrame(log).reindex(columns=columns).to_csv(path, mode="a", header=False, index=False)
    eligible = table[table.cv_MAE <= table.cv_MAE.min() + 0.005]
    chosen = eligible.sort_values(["unrelated_shortlisted", "cv_MAE"]).iloc[0]
    print(table.round(4).to_string(index=False))
    return chosen


def save_model(version, featurizer, model, columns, metadata):
    folder = ROOT / "models" / version
    folder.mkdir(parents=True, exist_ok=True)
    joblib.dump({"pipeline": Pipeline([("features", featurizer), ("model", model)]),
                 "columns": list(columns), "version": version}, folder / "model.joblib", compress=3)
    (folder / "metadata.json").write_text(json.dumps(
        {"model_version": version, **metadata}, indent=2, default=float))


def build_folds(dev, groups):
    """Fit the featurizer once per fold (on that fold's training part only) and cache it."""
    folds = []
    featurizers.clear()
    for tr, va in GroupKFold(n_splits=CV_FOLDS, shuffle=True, random_state=SEED).split(dev, groups=groups):
        feat = PairFeaturizer(as_of=TRAIN_AS_OF).fit(dev.iloc[tr])
        folds.append((feat.transform(dev.iloc[tr]), dev.score.values[tr],
                      feat.transform(dev.iloc[va]), dev.score.values[va], va))
        featurizers.append((feat, tr, va))
    return folds


def cross_validate(make, params, columns, folds):
    train_mae, scores = [], []
    for x_tr, y_tr, x_va, y_va, _ in folds:
        model = make(**params).fit(x_tr[columns], y_tr)
        train_mae.append(regression_metrics(y_tr, model.predict(x_tr[columns]))["MAE"])
        scores.append(regression_metrics(y_va, np.clip(model.predict(x_va[columns]), 0, 1)))
    out = {f"cv_{k}": float(np.mean([s[k] for s in scores])) for k in scores[0]}
    out["cv_MAE_std"] = float(np.std([s["MAE"] for s in scores]))
    out["train_MAE"] = float(np.mean(train_mae))
    return out


def main():
    train, _ = validate_and_clean(load_pairs("train"))
    external, _ = validate_and_clean(load_pairs("external"))
    dev, test, g_dev, g_test = dev_test_split(train)
    assert not set(g_dev) & set(g_test), "job descriptions leaked between development and test"
    data_hash = hashlib.sha256((DATA_RAW / "resume_jd_training_800.csv").read_bytes()).hexdigest()[:12]
    run_id = dt.datetime.now().strftime("%Y%m%d-%H%M%S")

    print("Building cross-validation folds...")
    folds = build_folds(dev, g_dev)
    log, best = [], {}
    for name, (make, grid, columns) in MODELS.items():
        for params in ParameterGrid(grid):
            result = cross_validate(make, params, columns, folds)
            log.append({"run_id": run_id, "data_sha": data_hash, "model": name,
                        "params": json.dumps(params), "n_features": len(columns), **result})
            if name not in best or result["cv_MAE"] < best[name][0]["cv_MAE"]:
                best[name] = (result, params)
        print(f"{name:32s} CV MAE {best[name][0]['cv_MAE']:.4f}  {best[name][1]}")

    comparison = pd.DataFrame([{"model": n, "best_params": json.dumps(p), **r} for n, (r, p) in best.items()])
    comparison.to_csv(REPORTS / "model_comparison_cv.csv", index=False)
    winner = comparison.sort_values("cv_MAE").iloc[0]["model"]
    make, _, columns = MODELS[winner]
    params = best[winner][1]
    print("Selected by cross-validation:", winner, params)

    # Ablation: remove one feature group at a time from the winning model.
    ablation = [{"features": "all", **cross_validate(make, params, FEATURE_NAMES, folds)}]
    for group, names in FEATURE_GROUPS.items():
        for label, cols in ((f"without {group}", [c for c in FEATURE_NAMES if c not in names]),
                            (f"only {group}", names)):
            ablation.append({"features": label, **cross_validate(make, params, cols, folds)})
    pd.DataFrame(ablation).to_csv(REPORTS / "ablation.csv", index=False)
    for row in ablation:
        log.append({"run_id": run_id, "data_sha": data_hash, "model": winner + " [ablation: " + row["features"] + "]",
                    "params": json.dumps(params), **{k: v for k, v in row.items() if k != "features"}})

    # Append to the experiment log (history is kept across runs).
    path = REPORTS / "experiments.csv"
    pd.DataFrame(log).to_csv(path, mode="a", header=not path.exists(), index=False)

    # Out-of-fold predictions of the winner (honest predictions on development data).
    oof = np.zeros(len(dev))
    for x_tr, y_tr, x_va, _, va in folds:
        oof[va] = np.clip(make(**params).fit(x_tr[columns], y_tr).predict(x_va[columns]), 0, 1)

    # Final fit on development data, then score the untouched test sets.
    featurizer = PairFeaturizer(as_of=TRAIN_AS_OF).fit(dev)
    x_dev, x_test, x_ext = (featurizer.transform(df) for df in (dev, test, external))
    sets = {"holdout": (x_test, test, g_test), "external": (x_ext, external, pd.factorize(external.jd)[0])}
    rows, predictions, fitted = [], {}, {}
    for name, (mk, _, cols) in MODELS.items():
        model = mk(**best[name][1]).fit(x_dev[cols], dev.score)
        fitted[name] = model
        for set_name, (x, df, groups) in sets.items():
            p = np.clip(model.predict(x[cols]), 0, 1)
            predictions[(set_name, name)] = p
            rows.append({"set": set_name, "model": name, **all_metrics(df.score, p, groups)})
    pd.DataFrame(rows).to_csv(REPORTS / "test_results.csv", index=False)

    final = fitted[winner]
    for set_name, (x, df, _) in sets.items():
        out = pd.concat([df.reset_index(drop=True), x[columns]], axis=1)
        out["predicted"] = predictions[(set_name, winner)]
        out["baseline"] = predictions[(set_name, "Baseline: TF-IDF cosine")]
        out.to_csv(REPORTS / f"predictions_{set_name}.csv", index=False)
    pd.DataFrame({"score": dev.score, "predicted": oof, "industry": dev.industry}).to_csv(
        REPORTS / "predictions_oof.csv", index=False)

    # Learning curve: does more data still help?
    curve = []
    rng = np.random.RandomState(SEED)
    for share in (0.2, 0.4, 0.6, 0.8, 1.0):
        tr_m, va_m = [], []
        for x_tr, y_tr, x_va, y_va, va in folds:
            train_groups = np.delete(g_dev, va)
            fold_jobs = rng.permutation(np.unique(train_groups))   # jobs of this fold's training part
            mask = np.isin(train_groups, fold_jobs[: int(share * len(fold_jobs))])
            m = make(**params).fit(x_tr[columns][mask], y_tr[mask])
            tr_m.append(np.abs(m.predict(x_tr[columns][mask]) - y_tr[mask]).mean())
            va_m.append(np.abs(np.clip(m.predict(x_va[columns]), 0, 1) - y_va).mean())
        curve.append({"share_of_jobs": share, "train_MAE": np.mean(tr_m), "validation_MAE": np.mean(va_m)})
    curve = pd.DataFrame(curve)
    curve.to_csv(REPORTS / "learning_curve.csv", index=False)
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.plot(curve.share_of_jobs, curve.train_MAE, "o-", label="training", color="#2a6fbb")
    ax.plot(curve.share_of_jobs, curve.validation_MAE, "o-", label="validation", color="#d9822b")
    ax.set(title="Learning curve", xlabel="share of training jobs used", ylabel="MAE"); ax.legend()
    fig.tight_layout(); fig.savefig(FIGURES / "09_learning_curve.png", dpi=130); plt.close(fig)

    metrics = {s: next(r for r in rows if r["set"] == s and r["model"] == winner) for s in sets}
    common = {"package_version": matcher.__version__, "run_id": run_id, "data_sha256_prefix": data_hash,
              "seed": SEED, "python": platform.python_version(), "scikit_learn": sklearn.__version__}
    save_model(V1, featurizer, final, columns, {
        **common, "algorithm": winner, "params": params, "features": list(columns),
        "training_rows": len(dev), "cv": best[winner][0], "test_metrics": metrics})

    # ---------------------------------------------------------------- robustness stage
    # v1.1.0 is always a tuned gradient boosting model, even if another model wins above.
    make, _, columns = MODELS["Gradient boosting"]
    params = best["Gradient boosting"][1]
    chosen = robustness_stage(dev, folds, params, run_id, data_hash)
    share, monotone = float(chosen.negative_share), bool(chosen.monotonic)
    print("v1.1.0 settings chosen on development data:", {"monotonic": monotone, "negative_share": share})
    x, y = x_dev, dev.score.to_numpy()
    if share:
        neg = cross_domain_pairs(dev, int(share * len(dev)), SEED)
        x = pd.concat([x_dev, featurizer.transform(neg)], ignore_index=True)
        y = np.concatenate([y, neg.score])
    extra = {"monotonic_cst": [MONOTONE.get(f, 0) for f in columns]} if monotone else {}
    v11 = make(**params, **extra).fit(x[columns], y)
    v11_rows = []
    for set_name, (xs, df, groups) in sets.items():
        p = np.clip(v11.predict(xs[columns]), 0, 1)
        v11_rows.append({"set": set_name, "model": "Gradient boosting v1.1.0", **all_metrics(df.score, p, groups)})
        out = pd.read_csv(REPORTS / f"predictions_{set_name}.csv")
        out["predicted_v1_0"], out["predicted"] = out["predicted"], p
        out.to_csv(REPORTS / f"predictions_{set_name}.csv", index=False)
    pd.DataFrame(rows + v11_rows).to_csv(REPORTS / "test_results.csv", index=False)
    save_model(MODEL_VERSION, featurizer, v11, columns, {
        **common, "algorithm": "Gradient boosting", "params": {**params, "monotonic": monotone,
        "negative_share": share}, "features": list(columns), "training_rows": len(y),
        "cv": chosen.to_dict(), "test_metrics": {r["set"]: r for r in v11_rows}})

    importance = permutation_importance(v11, x_test[columns], test.score, n_repeats=20,
                                        random_state=SEED, scoring="neg_mean_absolute_error")
    imp = pd.Series(importance.importances_mean, index=columns).sort_values()
    imp.to_csv(REPORTS / "feature_importance.csv", header=["mae_increase_when_shuffled"])
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.barh(imp.index, imp.values, color="#2a6fbb")
    ax.set(title="Permutation importance on hold-out test (v1.1.0)", xlabel="increase in MAE when shuffled")
    fig.tight_layout(); fig.savefig(FIGURES / "08_feature_importance.png", dpi=130); plt.close(fig)
    rows += v11_rows

    pd.set_option("display.width", 250)
    print(comparison.drop(columns="best_params").round(4).to_string(index=False))
    print(pd.DataFrame(rows).round(3).T.to_string())
    print(pd.DataFrame(ablation).round(4).to_string(index=False))
    print(imp.round(4).to_string()); print(curve.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
