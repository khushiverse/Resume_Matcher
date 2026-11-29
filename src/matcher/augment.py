"""Cross-domain negative sampling (used by model v1.1.0 training only).

Problem found in v1.0.0: in the training file, poor matches usually also differ in
seniority. The model learned "same level and enough years -> good match", so a plant
manager's resume could score high for a senior legal job.

Fix: add training pairs that combine a job with a resume from an unrelated industry and
give them a "weak match" score. These labels are an assumption, not annotations.
"""
import numpy as np
import pandas as pd

# Industry pairs with real skill overlap. They are never used to create negatives.
RELATED = [
    {"Software Engineering / Tech", "Data Science / ML / AI", "DevOps / Infrastructure", "Cybersecurity"},
    {"Product Management", "Software Engineering / Tech", "Design / UX / Creative", "Data Science / ML / AI"},
    {"Product Management", "Marketing / Growth"},
    {"Marketing / Growth", "Sales / Business Development", "Design / UX / Creative"},
    {"Finance / Banking", "Legal / Compliance"},
    {"Human Resources", "Education / EdTech"},
    {"Healthcare / Biotech", "Data Science / ML / AI"},
    {"Education / EdTech", "Design / UX / Creative"},
]


def unrelated(a: str, b: str) -> bool:
    return a != b and not any(a in group and b in group for group in RELATED)


def cross_domain_pairs(df: pd.DataFrame, n: int, seed: int, low=0.05, high=0.20) -> pd.DataFrame:
    """n pairs of (job from one row, resume from an unrelated-industry row of `df`)."""
    rng = np.random.RandomState(seed)
    industry = df.industry.to_numpy()
    rows = []
    for _ in range(n):
        j = rng.randint(len(df))
        candidates = [i for i in range(len(df)) if unrelated(industry[i], industry[j])]
        if not candidates:
            continue
        r = candidates[rng.randint(len(candidates))]
        rows.append({"resume": df.resume.iat[r], "jd": df.jd.iat[j], "industry": industry[j],
                     "score": rng.uniform(low, high)})
    return pd.DataFrame(rows)
