# Error analysis (model v1.1.0)

Candidates are the largest errors, listed by `scripts/evaluate.py` in
`reports/error_candidates.md`. Row numbers refer to `reports/predictions_holdout.csv` and
`reports/predictions_external.csv`. Scores are on a 0-1 scale.

## Overall pattern

| Match type | Average error (hold-out / external) | Direction |
|---|---|---|
| weak | 0.14 / 0.24 | predicted too high |
| hard negative | 0.16 / 0.21 | predicted too high |
| partial | 0.11 / 0.15 | slightly high |
| good | 0.12 / 0.11 | slightly low |
| strong | 0.22 / 0.18 | predicted too low |

Predictions are pulled toward the middle: the model is unsure at both ends.

## Case 1 - Seniority and skills hide the wrong specialisation (hold-out 77)

- **Job:** Director of Data Science and AI (LLM applications).
- **Resume:** Chief Data Scientist, 18 years.
- **True 0.22, predicted 0.76.** TF-IDF baseline 0.67.
- **Why:** 5 of 9 detected skills match, years and level fit. The label says the
  specialisation differs; no feature represents specialisation. Word-level features also
  cannot tell "mentions LLM-powered search once" from "leads LLM engineering".
- **Fix:** sentence-level matching of each requirement against resume evidence.
- **Note:** this label is itself debatable.

## Case 2 - Unrelated candidate scored as a good match (external 147)

- **Job:** Process Engineer, manufacturing, 2-5 years.
- **Resume:** Marketing Manager, 6.8 years.
- **True 0.08, predicted 0.67.** No required skill matched.
- **Why:** years and education pass. Generic wording ("process improvements",
  "cross-functional teams") raises text similarity (TF-IDF 0.07, high for this data).
- **What helps now:** the guardrail changes "Shortlist" to "Review" because no skill matches.
  The score itself is still wrong.
- **Fix:** more cross-domain negatives; down-weight generic phrases; domain classifier.

## Case 3 - Different words for the same field (external 25)

- **Job:** Senior AI Engineer (LLM applications, Python, backend).
- **Resume:** ML Engineer: Pandas, NumPy, TensorFlow, NLP.
- **True 0.74, predicted 0.25.**
- **Why:** only 1 of 15 detected skills matches. "Python" is never written although Pandas
  and NumPy are Python libraries. The JD lists many tools, which are all counted as equally
  required.
- **Fix:** skill hierarchy (Pandas implies Python), weight requirements by importance.

## Case 4 - Wrong label (hold-out 9)

- **Job:** Revenue Enablement Manager. **Resume:** Associate General Counsel.
- **True 0.80, predicted 0.26.**
- **Why:** the model is probably right. Nothing in the resume covers sales enablement.
- **Fix:** human review of labels. Such pairs also train the model to ignore content.

## Case 5 - Generic synthetic resume (hold-out 124)

- **Job:** AI Analytics Engineer (SQL, Snowflake, Databricks, LLMs).
- **Resume:** titled only "Professional", software engineering skills (React, Django, AWS).
- **True 0.84, predicted 0.29.**
- **Why:** no detected required skill, no meaningful job title. The label looks doubtful.
- **Also found:** the JD text carries long salary, privacy and fraud-warning sections that
  dilute similarity. Some salary lines are now filtered; the rest remain.

## Case 6 - Entry-level candidate under-scored (external 32)

- **Job:** Junior Brand Designer. **Resume:** Visual Designer, 1.5 years, UX tools.
- **True 0.85, predicted 0.49.** Baseline 0.84 (much closer).
- **Why:** 1 of 12 detected skills matches. The JD lists Adobe Creative Suite, Photoshop,
  Illustrator and InDesign separately, so one gap counts four times.
- **Fix:** group related skills; for entry roles, weigh tool lists less.

## Case 7 - Strong candidate barely separated from weak evidence (sample files)

- **Job:** Data Analyst, 2+ years.
- Resume with 9/10 skills and 3 years: **76.8**. Resume with 3/10 skills and 1 year: **74.6**.
- **Why:** similar field, titles and vocabulary dominate. The training data's median skill
  coverage for "strong" pairs is only 0.33, so the model learned that high coverage is not
  necessary.
- **What helps now:** the experience guardrail gives "Review" to the second candidate.
- Separately, "Data Analysis" is reported missing for the first candidate although she is a
  Data Analyst: skills are matched literally.

## Parsing errors seen during review

| Problem | Example | Status |
|---|---|---|
| Salary text read as a skill ("Compensation") | many JDs | partly fixed by line filtering |
| "CAD" (currency) read as design software | one JD | fixed |
| Job title wrong or empty | "key and senior advisor", "Director" cut short | open |
| Unlisted skills | "dbt", "Burp Suite", "Bloom's taxonomy" | open |
