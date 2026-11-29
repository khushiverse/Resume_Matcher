"""Metrics for the three questions that matter: is the score accurate, is the decision
right, and are candidates for the same job ranked correctly?"""
import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import (accuracy_score, f1_score, mean_absolute_error, mean_squared_error,
                             ndcg_score, precision_score, r2_score, recall_score, roc_auc_score)

from .config import SHORTLIST_AT, recommendation


def regression_metrics(y, p) -> dict:
    # Rank correlation is undefined when every prediction is identical (the mean predictor).
    rho = spearmanr(y, p).statistic if np.ptp(p) > 0 else 0.0
    return {"MAE": mean_absolute_error(y, p), "RMSE": mean_squared_error(y, p) ** 0.5,
            "R2": r2_score(y, p), "Spearman": rho}


def decision_metrics(y, p) -> dict:
    true = [recommendation(v) for v in y]
    pred = [recommendation(v) for v in p]
    y_bin, p_bin = np.asarray(y) >= SHORTLIST_AT, np.asarray(p) >= SHORTLIST_AT
    return {"Accuracy_3class": accuracy_score(true, pred),
            "MacroF1_3class": f1_score(true, pred, average="macro"),
            "Shortlist_precision": precision_score(y_bin, p_bin, zero_division=0),
            "Shortlist_recall": recall_score(y_bin, p_bin, zero_division=0),
            "Shortlist_F1": f1_score(y_bin, p_bin, zero_division=0),
            "Shortlist_ROC_AUC": roc_auc_score(y_bin, p)}


def ranking_metrics(y, p, groups) -> dict:
    """Average over job descriptions that have at least two candidates."""
    y, p, groups = map(np.asarray, (y, p, groups))
    top1, ndcg, pairs, chance = [], [], [], []
    for g in np.unique(groups):
        m = groups == g
        yt, pt = y[m], p[m]
        if len(yt) < 2:
            continue
        best = yt == yt.max()
        top1.append(best[pt == pt.max()].mean())   # ties count as a random pick among them
        chance.append(best.mean())
        ndcg.append(ndcg_score([yt], [pt]))
        i, j = np.triu_indices(len(yt), 1)
        differ = yt[i] != yt[j]
        if differ.any():
            agree = np.sign(yt[i] - yt[j])[differ] * np.sign(pt[i] - pt[j])[differ]
            pairs.append(np.mean((agree + 1) / 2))
    return {"Top1_accuracy": np.mean(top1), "Top1_random_baseline": np.mean(chance),
            "NDCG": np.mean(ndcg), "Pairwise_order_accuracy": np.mean(pairs), "Jobs": len(top1)}


def all_metrics(y, p, groups) -> dict:
    return {**regression_metrics(y, p), **decision_metrics(y, p), **ranking_metrics(y, p, groups)}
