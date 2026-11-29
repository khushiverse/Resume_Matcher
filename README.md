# Resume - Job Description Matching System

Upload a job description and a resume. The system returns a match score, matched and missing
skills, an experience check and a recommendation.

```json
{
  "match_score": 76.8,
  "skills_match": "9/10",
  "experience_match": "Good",
  "missing_skills": ["Data Analysis"],
  "recommendation": "Shortlist"
}
```

![Web interface](docs/images/ui.png)

## Read this first

| | |
|---|---|
| **What works** | On unseen job descriptions the model's average error is **0.154** (on a 0-1 scale), against **0.208** for a TF-IDF baseline. |
| **What does not** | On **real** resumes it separates same-profession from unrelated resumes poorly (AUC **0.54**, TF-IDF baseline **0.74**). It was trained on synthetic resumes. |
| **Biggest data problem** | The labels are synthetic and some are clearly wrong. |
| **Can it be gamed?** | Yes. Copying the job's skill list into an unrelated resume gets it a "Shortlist" in most cases. |

This is a prototype. It must not be used to screen or reject real applicants.

## Output format and score meaning (CampusPe)

`predict(resume, job_description)` returns a JSON-serialisable dict with: `match_score` (0-100), `suitability`
(Suitable / Partially Suitable / Unsuitable), `matched_skills`, `missing_mandatory_requirements`,
`experience_assessment`, `qualification_assessment`, `explanation`, `score_meaning`, plus the earlier fields
(`skills_match`, `missing_skills`, `recommendation`, `warnings`, ...).

- **Score**: model estimate of similarity to resumes labelled good matches. >=60 Suitable, 35-60 Partially Suitable, <35 Unsuitable. Not a probability.
- **Missing information vs confirmed mismatch**: `confirmed_mismatch` only when the resume states a value that falls short
  (e.g. 1 year stated, 2 required). `information_missing` means the resume does not say (no years or degree found).
  `not_evidenced` means a required skill keyword was not found. That is weaker than proving the candidate lacks it.
- Answers to the six CampusPe questions: [docs/CAMPUSPE_CRITICAL_THINKING.md](docs/CAMPUSPE_CRITICAL_THINKING.md).

## 1. Problem understanding

Given one job description (JD) and one resume, estimate how well they match and explain why.

I treat it as three connected tasks:

1. **Parsing** - read skills, years of experience, education and seniority from free text.
2. **Scoring** - predict a score from 0 to 1 (regression). This also lets candidates be ranked.
3. **Deciding** - turn the score and the parsed evidence into Shortlist / Review / Not Shortlisted.

What matters most is behaviour on job descriptions never seen in training, so every test split
is by job description.

## 2. Setup and running

Requires Python 3.12 or 3.13.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt    # includes the spaCy word-vector model (~35 MB)

streamlit run app.py                                # web interface
python predict.py --resume data/sample/resume_strong.pdf --jd data/sample/job_data_analyst.pdf
pytest -q                                           # tests
```

From Python:

```python
import sys; sys.path.insert(0, "src")
from matcher.predict import predict
result = predict(resume_text, job_description_text)   # also accepts pathlib.Path to PDF/TXT
```

Reproduce everything (about 8 minutes on 2 CPU cores):

```bash
python scripts/eda.py             # data quality + EDA figures
python scripts/train.py           # compare, tune, select, save models
python scripts/download_data.py   # real resumes for the generalization test (65 MB)
python scripts/evaluate.py        # evaluation, robustness probes, error candidates
```

`train.py` appends to `reports/experiments.csv`, so every run is kept.

## 3. Datasets

| Dataset | Size | Used for | Licence as published |
|---|---|---|---|
| [ResumeAI pairs](https://github.com/dlepighe1/Resume-jd-matcher), training file | 815 pairs, 255 JDs | Training + hold-out test | MIT (job texts excluded, see below) |
| Same repository, external file | 212 pairs, 53 other JDs | Second test set | MIT (same caveat) |
| [Resume Classification Dataset](https://github.com/noran-mohamed/Resume-Classification-Dataset) | 13,389 real resumes, 43 categories | Generalization test only | MIT |
| [spaCy `en_core_web_md`](https://github.com/explosion/spacy-models) | 20,000 word vectors | Semantic similarity features | MIT |

- In the pair data the **job descriptions are real** (scraped public LinkedIn postings); the
  **resumes and scores are synthetic**. Its data card says the posting text remains the
  property of the posting organisations and is not covered by the licence. It is included
  here for non-commercial, educational reproduction only.
- Only the data of that repository is used. No code or model from it is used.
- The real resumes contain personal details, so they are downloaded by script and **not**
  stored here.

Full data-quality report: [docs/DATA.md](docs/DATA.md).

## 4. Assumptions

- The dataset's score rubric is the target: >= 0.60 good match, 0.35-0.60 partial, < 0.35 poor.
  Recommendations use the same thresholds.
- A skill counts only if it (or a listed alias) is written in the text.
- A stated figure ("5 years of experience") wins over a figure computed from job dates.
- In a JD, skills outside a "Preferred / Nice to have" section are treated as required.
- Resumes from an unrelated industry are weak matches (used for extra training pairs).
- English text; PDFs contain selectable text.

## 5. Exploratory data analysis

Relationships with the score were studied on development data only.

| # | Finding | Consequence |
|---|---|---|
| 1 | Skill overlap rises with match quality (median coverage: weak 0.00, hard negative 0.11, partial 0.25, good 0.29, strong 0.33), but partial, good and strong overlap heavily. | Skills help but cannot decide alone. |
| 2 | TF-IDF similarity barely separates partial (0.054) from good (0.054); 22% of hard negatives score above the median partial pair. | Word overlap is only a baseline. |
| 3 | Seniority difference has the strongest negative correlation with score (Spearman -0.37). | Added seniority features. (This later caused a shortcut, see error analysis.) |
| 4 | Experience is not "more is better": mean score is 0.40 when 4+ years short, 0.67 with 1-4 extra, and **falls to 0.48** with 4+ extra. | Chose models that can learn non-linear effects. |
| 5 | Education says little: degree level correlates about -0.03, matching study field only 0.13; education alone is barely better than guessing the mean (CV MAE 0.236 vs 0.239). | Kept for explanation, little weight expected. |
| 6 | Resume length differs sharply: training is bimodal (median 81 and 264 words by source), external median 106. | No resume-length features; expect distribution shift. |
| 7 | Skills found per JD range from about 6 (Sales) to about 18 (DevOps). | Skill features are less reliable in some industries. |
| 8 | 35 of 326 good/strong development pairs (11%) share **no** detected required skill. | Possible label noise (confirmed by reading some). |

Figures are in `reports/figures/`, numbers in `reports/eda_numbers.json`.

## 6. Preprocessing

1. Validation: drop rows with missing text, out-of-range score, under 30 words, or duplicate
   pairs (none were found).
2. Cleaning: normalise quotes and dashes, remove markdown escapes (`5\+ years`), bullets and
   `[Company]` placeholders.
3. Privacy and fairness: remove e-mail, phone, links, the leading name line and "City, ST" lines.
4. Sections: split resumes by headings; split JDs into required and preferred text; drop legal,
   salary and benefits lines.
5. Leakage control:
   - `match_type`, `reasoning`, `resume_level`, `jd_level`, `hard_neg_subtype` are **never used
     as inputs**: they were written with the label. (`industry` is used only to build extra
     training pairs and to report results by category.)
   - Splits are grouped by job description (near-duplicates, cosine >= 0.90, grouped together).
   - TF-IDF vocabularies are fitted inside each cross-validation fold.

## 7. Feature engineering

24 features, each describing the **relationship** between the two documents.

| Group | Features | Idea |
|---|---|---|
| Lexical (4) | TF-IDF cosine (full JD, required part), character n-gram cosine, title similarity | Shared words |
| Semantic (3) | LSA topic cosine, spaCy word-vector cosine (document and title) | Related words |
| Skills (7) | required and preferred coverage, rarity-weighted coverage, matched and missing counts, JD skill count, Jaccard | Explicit requirements |
| Experience (6) | years ratio and gap, required years, unknown flag, seniority difference | Level fit |
| Education (4) | degree met, degree gap, field overlap, certification overlap | Qualifications |

**Why a skill dictionary instead of a trained NER model?** There are no skill annotations to
train on, and a dictionary is easy to inspect and correct. The price is that unlisted skills
are invisible.

**Why not a transformer (Sentence-BERT)?** Its weights could not be downloaded in the
environment used to build this. Averaged word vectors and LSA are weaker substitutes. This is
the first improvement to try.

## 8. Models and selection

- 20% of JDs held out (166 pairs). 5-fold grouped cross-validation on the other 649 pairs.
- Grid search; **winner chosen by cross-validation MAE only**.

| Model | CV MAE | CV Spearman | Train MAE | Best parameters |
|---|---|---|---|---|
| Mean predictor (floor) | 0.239 | 0.00 | 0.239 | |
| **Baseline: TF-IDF cosine** | 0.202 | 0.51 | 0.202 | |
| Ridge regression | 0.182 | 0.60 | 0.175 | alpha=100 |
| SVR (RBF) | 0.159 | 0.66 | 0.130 | C=0.3, gamma=0.03, epsilon=0.1 |
| Random forest | 0.158 | 0.67 | 0.068 | no depth limit, leaf=2 |
| **Gradient boosting** | **0.157** | 0.67 | 0.111 | depth=3, 300 trees, rate=0.02, leaf=10, L2=1 |

- The top three are effectively tied (fold-to-fold standard deviation is about 0.013). Gradient
  boosting also has a much smaller train/validation gap than the random forest.
- **Underfitting:** Ridge is clearly worse on train and validation: the relationship is not linear.
- **Overfitting:** random forest train 0.068 vs validation 0.158. Gradient boosting still
  has a gap (0.111 vs 0.157). It was limited with shallow trees, small learning rate, minimum
  leaf size and L2.
- **Learning curve:** validation error falls from 0.175 to about 0.157 and flattens. A little
  more of the same data would help only slightly; better data and features matter more.

### Version 1.1.0: fixing a shortcut

Version 1.0.0 (the table's winner) gave high scores to some completely unrelated pairs, for
example a manufacturing resume for a senior legal job. In training data, bad matches usually
differ in seniority, so "same level" had become a shortcut. Two remedies were compared on
development data:

| Monotonic constraints | Extra unrelated pairs | CV MAE | Unrelated pairs shortlisted |
|---|---|---|---|
| no | 0% | 0.157 | 4.7% |
| no | 15% | 0.151 | 2.3% |
| **no** | **30%** | **0.152** | **2.3%** |
| yes | 0% | 0.168 | 4.8% |
| yes | 15% | 0.166 | 3.2% |
| yes | 30% | 0.165 | 2.1% |

Rule: within 0.005 of the best MAE, take the fewest unrelated shortlists. Result: **30% extra
pairs, no monotonic constraints**.

**Honesty note:** the problem was noticed by looking at external-test errors, so the external
numbers for v1.1.0 are somewhat optimistic. Parser bugs found in test errors (salary text read
as skills, "CAD" as currency) were also fixed before the final run. The real-resume test was
first run after v1.1.0 was designed.

### Guardrails

The score is never changed, but "Shortlist" becomes "Review" if **no required skill** is found
or experience is **below 60%** of the requirement. On development data (out-of-fold
predictions of an earlier run), shortlists with low experience were correct 54% of the time
against 75% otherwise; with no matching skill, 59%.

## 9. Evaluation metrics

| Metric | Question it answers |
|---|---|
| MAE (main), RMSE, R2 | How far is the score from the label? |
| Spearman | Is the ordering right overall? |
| Accuracy, macro-F1, shortlist precision / recall / F1, ROC-AUC | Is the decision right? |
| Top-1 accuracy, pairwise order accuracy, NDCG per JD | Among candidates for one job, is the best one on top? |

MAE is the main metric because it is easy to explain ("off by 15 points on average").
NDCG is high even for the mean predictor (0.83-0.89) with so few candidates per job, so it is
not informative here.

## 10. Results

**Hold-out test** (166 pairs, 51 unseen JDs)

| Model | MAE | Spearman | 3-class acc. | Shortlist P / R / F1 | Top-1 (random 0.32) |
|---|---|---|---|---|---|
| TF-IDF baseline | 0.208 | 0.49 | 0.38 | 0.67 / 0.60 / 0.63 | 0.53 |
| Ridge | 0.183 | 0.61 | 0.50 | 0.71 / 0.69 / 0.70 | 0.71 |
| SVR | 0.164 | 0.66 | 0.62 | 0.73 / 0.73 / 0.73 | 0.65 |
| Random forest | 0.160 | 0.66 | 0.62 | 0.73 / 0.75 / 0.74 | 0.69 |
| Gradient boosting v1.0.0 | 0.155 | 0.68 | 0.70 | 0.76 / 0.80 / 0.78 | 0.66 |
| **v1.1.0** | **0.154** | 0.67 | 0.68 | 0.80 / 0.74 / 0.77 | 0.68 |

**External test** (212 pairs, 53 other JDs, shorter resumes, more hard cases)

| Model | MAE | Spearman | 3-class acc. | Shortlist P / R / F1 | Top-1 (random 0.25) |
|---|---|---|---|---|---|
| TF-IDF baseline | 0.228 | 0.69 | 0.27 | 0.71 / 0.61 / 0.66 | 0.68 |
| Ridge | 0.207 | **0.76** | 0.43 | 0.76 / 0.83 / **0.79** | **0.81** |
| SVR | 0.223 | 0.61 | 0.43 | 0.61 / 0.65 / 0.63 | 0.68 |
| Random forest | 0.231 | 0.67 | 0.43 | 0.65 / 0.83 / 0.73 | 0.74 |
| Gradient boosting v1.0.0 | 0.222 | 0.68 | 0.46 | 0.65 / 0.88 / 0.75 | 0.64 |
| **v1.1.0** | **0.190** | 0.71 | **0.56** | 0.70 / 0.80 / 0.75 | 0.74 |

95% intervals (bootstrap over jobs) for the difference in MAE:

| Comparison | Hold-out | External |
|---|---|---|
| v1.1.0 minus baseline | -0.073 to -0.033 (better) | -0.051 to -0.025 (better) |
| v1.1.0 minus v1.0.0 | -0.011 to +0.010 (**no clear difference**) | -0.039 to -0.026 (better) |

**Ridge ranks candidates better than the selected model on the external set.** The more flexible
model fits the training distribution better and transfers worse. I did not switch after seeing
this, because that would mean choosing on test data. With a new test set, Ridge deserves a
second look.

With guardrails (v1.1.0): shortlist precision / recall is 0.80 / 0.69 on hold-out (model only:
0.80 / 0.74) and **0.87 / 0.65** on external (model only: 0.70 / 0.80). Guardrails trade recall
for precision; on hold-out they gave no precision gain.

### Performance by industry (v1.1.0, both test sets pooled, 18-38 pairs each)

| Best | MAE | Weakest | MAE |
|---|---|---|---|
| DevOps | 0.119 | Marketing | 0.216 |
| Cybersecurity | 0.130 | Legal | 0.212 |
| Finance | 0.140 | Healthcare | 0.203 |

All 14 are in `reports/performance_by_industry.csv`. Samples are small: treat as indicative.

### Generalization to real resumes

2,000 pairs: 50 unseen JDs, each with 20 real resumes from the same profession and 20 from
unrelated ones. This is a proxy (same profession is not the same as a good match).

| Model | AUC per job | Precision@5 | Shortlisted: same / unrelated |
|---|---|---|---|
| **TF-IDF baseline** | **0.74** | **0.82** | - |
| v1.0.0 | 0.54 | 0.57 | 29% / 28% |
| v1.1.0 | 0.54 | 0.56 | 23% / 20% |
| v1.1.0 with guardrails | - | - | 14% / 4.7% |

**The learned model does not generalise to real resumes.** AUC ranges from 0.82 (DevOps) to
0.36 (Legal). Likely reasons:

- Real resumes are longer (average about 650 words against about 200), so feature values move
  outside the training range (average LSA similarity 0.16 in the synthetic test data, about
  0.5 on real resumes).
- The model leans on experience and seniority, which carry no signal in this test
  (AUC about 0.50).
- Some training labels reward level fit even when content does not match.

For real-world ranking today, the TF-IDF baseline would be the safer choice.

### Robustness checks (v1.1.0, hold-out / external)

| Change to the resume | Result |
|---|---|
| Add all missing required skills | score up in 98% / 99% (average +0.25 / +0.26) |
| Remove matched skills | score down in 92% / 91% |
| Change the name | no change (name lines are removed) |
| Add a hobbies line | average change about 0, but up to 0.10 / **0.26** for single pairs |
| **Unrelated resume pastes the JD's skill list** | shortlisted rises from 3% / 7% to **84% / 92%** |

The name test only covers the standard header layout. It is **not** a fairness audit.

## 11. Error analysis

Seven cases with causes: [docs/ERROR_ANALYSIS.md](docs/ERROR_ANALYSIS.md).

## 12. Limitations

- Synthetic resumes and scores, with some wrong labels. Results measure agreement with those
  labels, not hiring quality.
- Poor transfer to real resumes.
- Keyword stuffing works.
- Skills are matched literally: no proficiency, recency, negation ("no Java experience") or
  implied skills.
- Parsing is rule-based. 97% of items in synthetic skill lists are recognised, but this was
  measured on clean synthetic text and **no hand-labelled parsing accuracy exists**. A job
  title is not detected for 14% of test JDs, required years for 11%.
- In synthetic resumes, stated years and job dates agree within one year only 22% of the time.
- No OCR; two-column or table PDFs may be read in the wrong order.
- Sometimes the score barely separates candidates whose evidence differs a lot (in the sample
  files: 76.8 for 9/10 skills, 74.6 for 3/10).
- English, mostly US office jobs. No fairness evaluation across demographic groups.
- The model file is a pickle: load only files you created.

## 13. Future improvements

1. Human-labelled pairs on real resumes (even 300 with two raters), as the new test set.
2. Sentence-transformer embeddings and a cross-encoder re-ranker.
3. Train on real resume text; scale features by document length.
4. Score skills **with evidence** (used in a job entry, how recently) to resist stuffing.
5. A trained NER model or an open skill taxonomy such as ESCO.
6. Test a blend of the text-similarity baseline and the model on a fresh real-resume set.
7. Fairness audit before any real use.

## 14. Critical thinking questions

[docs/CRITICAL_THINKING.md](docs/CRITICAL_THINKING.md)

## 15. AI tool usage

[docs/AI_USAGE.md](docs/AI_USAGE.md)

## Project structure

```
app.py, predict.py        web interface, command line
src/matcher/              skills, parsing, features, augment, data, metrics, predict, io
scripts/                  eda, train, evaluate, download_data, make_samples
models/v1.0.0, v1.1.0     metadata.json; v1.1.0 pipeline included, train.py recreates v1.0.0
reports/                  experiment log, result tables, predictions, figures
data/raw, data/sample     datasets, fictional demo documents
tests/                    automated tests
docs/                     data report, error analysis, critical thinking, AI usage
```
