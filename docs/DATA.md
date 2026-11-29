# Data and data-quality report

## Sources

| File | Source | Version | Stored in repo |
|---|---|---|---|
| `data/raw/resume_jd_training_800.csv` | github.com/dlepighe1/Resume-jd-matcher | commit `79f70c9` | yes |
| `data/raw/external_test_200_pairs.csv` | same | same | yes |
| `data/raw/real_resumes.csv` | github.com/noran-mohamed/Resume-Classification-Dataset | commit `53db097` | no (`scripts/download_data.py`, checksum verified) |

The licence of the pair dataset is in `data/raw/LICENSE.pairs-dataset.txt`. Its authors state
that job descriptions were scraped from LinkedIn, that this text stays the property of the
posting organisations, and that resumes and scores are synthetic. The real resumes were
collected by scraping images and a resume site and converted with OCR; the compiler publishes
them under MIT, but the rights of the original authors are unclear. They are used only to
test generalization.

## Schema used

| Column | Used as | Note |
|---|---|---|
| `resume`, `jd` | input | |
| `score` | target, 0.051 - 0.948 | |
| `industry` | analysis and extra training pairs | not a model feature |
| `match_type`, `reasoning`, `resume_level`, `jd_level`, `hard_neg_subtype`, `source` | **not inputs** | written with the label (leakage) or unavailable for a real user |

## Quality checks

| Check | Result | Action |
|---|---|---|
| Missing values in used columns, score outside 0-1 | 0 | validated in code |
| Texts under 30 words | 0 | validated in code |
| Duplicate pairs | 0 | validated in code |
| Resume repeated across pairs | none (815 and 212 unique) | |
| Job descriptions repeated | 255 JDs in 815 pairs | **group split by JD** |
| JD or resume shared between the two files | 0 | |
| Markdown escapes (`\+`, `\-`) | 283 training rows | cleaned |
| `[Company]` placeholders | 584 training rows | cleaned |
| Legal, salary, benefits boilerplate in JDs | common | filtered line by line (imperfect) |
| Class balance (5 match types) | 105 to 206 per type | acceptable |
| Score bands | do not overlap between good / partial / strong | cleaner than real human judgement |
| Resume length | median 264 words (`original`) vs 81 (`expansion`); external 106 | no length features |
| Stated vs date-computed experience (test resumes) | within 1 year for only 22%, mean gap 2.8 years | prefer the stated value |
| Possible label noise | 35 of 326 good/strong development pairs share no detected required skill | documented, not removed |

Real resume file: 13,389 rows, 43 categories (47 to 410 per category), 1,214 exact duplicate
texts, an e-mail address in about 90%, OCR noise. Duplicates and texts outside 80-2,000 words
are removed before testing.

## Examples of wrong or doubtful labels

Hold-out set, labelled "strong" (reason given: "covers 90%+ of JD requirements"):

| Job description | Resume | Label |
|---|---|---|
| Revenue Enablement Manager (training customer-success teams) | Associate General Counsel | 0.81 |
| Accounting manager: consolidated statements, US GAAP, IFRS | Contracts Manager | 0.94 |

The resumes match the dataset's **industry tag** (Legal) but not the content of the posting.
Some JDs appear to carry the wrong tag, and resumes and scores followed the tag.

**Why were these not removed?** Removing pairs because they disagree with the model's own
features would make results look better by construction. The right fix is independent human
review.

## Collection and generation

I did not scrape or generate resumes myself. The only generated training data are the
**cross-domain negative pairs** (`src/matcher/augment.py`): a JD combined with a resume from an
unrelated industry, scored uniformly between 0.05 and 0.20. They are created from development
rows only and never added to any test set. The files in `data/sample/` are fictional demos
and are not used in training or evaluation.
