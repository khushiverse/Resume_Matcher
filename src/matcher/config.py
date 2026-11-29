"""Paths and constants used across the project. Change settings here, not in scripts."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"
MODEL_VERSION = "v1.1.0"          # the version used by predict() and the app
MODEL_DIR = ROOT / "models" / MODEL_VERSION

SEED = 42
TEST_SIZE = 0.20      # share of job-description groups held out
CV_FOLDS = 5

# "Present" in a resume is resolved to this date during training, so that results are
# reproducible. At prediction time today's date is used.
TRAIN_AS_OF = (2026, 1)

# Recommendation thresholds on the 0-1 score. They follow the label rubric of the dataset:
# >= 0.60 is a "good" or "strong" match, 0.35-0.60 is "partial", below 0.35 is a mismatch.
SHORTLIST_AT = 0.60
REVIEW_AT = 0.35


def recommendation(score: float) -> str:
    if score >= SHORTLIST_AT:
        return "Shortlist"
    if score >= REVIEW_AT:
        return "Review"
    return "Not Shortlisted"


# CampusPe labels for the three decisions (internal names are kept for the evaluation scripts)
SUITABILITY = {"Shortlist": "Suitable", "Review": "Partially Suitable", "Not Shortlisted": "Unsuitable"}
