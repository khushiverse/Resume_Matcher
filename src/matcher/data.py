"""Load, validate and split the labelled data."""
import numpy as np
import pandas as pd
from scipy.sparse.csgraph import connected_components
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import GroupShuffleSplit

from .config import DATA_RAW, SEED, TEST_SIZE
from .parsing import clean_text

# Columns the model may use. Everything else in the files (match_type, reasoning,
# resume_level, jd_level, hard_neg_subtype) was written together with the label and would
# leak the answer - and a real user would not have it.
INPUT_COLUMNS = ["resume", "jd"]
TARGET = "score"


def load_pairs(name: str) -> pd.DataFrame:
    files = {"train": "resume_jd_training_800.csv", "external": "external_test_200_pairs.csv"}
    return pd.read_csv(DATA_RAW / files[name])


def validate_and_clean(df: pd.DataFrame):
    """Drop unusable rows. Returns (clean frame, report of what was removed)."""
    report = {"rows_in": len(df)}
    df = df.copy()
    bad = df[INPUT_COLUMNS + [TARGET]].isna().any(axis=1) | ~df[TARGET].between(0, 1)
    report["missing_or_out_of_range"] = int(bad.sum())
    df = df[~bad]
    for col in INPUT_COLUMNS:
        short = df[col].str.split().str.len() < 30
        report[f"too_short_{col}"] = int(short.sum())
        df = df[~short]
    key = df.resume.map(clean_text).str.lower() + "||" + df.jd.map(clean_text).str.lower()
    report["duplicate_pairs"] = int(key.duplicated().sum())
    df = df[~key.duplicated()].reset_index(drop=True)
    report["rows_out"] = len(df)
    return df, report


def job_groups(jds: pd.Series, threshold: float = 0.90) -> np.ndarray:
    """Group id per row. Identical or near-identical job descriptions share a group, so
    they can never be split between training and testing."""
    cleaned = jds.map(clean_text)
    unique = list(dict.fromkeys(cleaned))
    matrix = TfidfVectorizer(stop_words="english").fit_transform(unique)
    similar = (matrix @ matrix.T) >= threshold
    _, labels = connected_components(similar, directed=False)
    lookup = dict(zip(unique, labels))
    return cleaned.map(lookup).to_numpy()


def dev_test_split(df: pd.DataFrame):
    """Split by job group: test-set job descriptions are never seen during training."""
    groups = job_groups(df.jd)
    splitter = GroupShuffleSplit(n_splits=1, test_size=TEST_SIZE, random_state=SEED)
    dev_idx, test_idx = next(splitter.split(df, groups=groups))
    dev, test = df.iloc[dev_idx].reset_index(drop=True), df.iloc[test_idx].reset_index(drop=True)
    return dev, test, groups[dev_idx], groups[test_idx]
