# Critical thinking: answers to the CampusPe questions

Numbers come from this repository (`reports/`, README sections 8-12). Items marked *(proposed)*
are not implemented or measured.

## 1. How would I verify that a model reporting 98% accuracy is reliable?

A high number is a reason to look for a shortcut. Checks, in order:

1. **Leakage.** Are the same JD, resume or near-duplicate in train and test? Here every split is
   grouped by job description (`tests/` asserts no resume overlap; hold-out has 51 unseen JDs).
2. **Baseline.** Does a trivial model get close? The TF-IDF baseline has 3-class accuracy 0.38 / 0.27
   (hold-out / external) and the mean predictor has R2 about 0, so those are the floors.
3. **Metric fit.** Accuracy hides class imbalance, so I report MAE, Spearman, shortlist precision / recall / F1, and top-1 per job.
4. **Train versus validation gap.** Random forest: train MAE 0.068 against CV MAE 0.158, a clear overfit signal.
5. **Different distribution.** The decisive check here was 2,000 real-resume pairs: the learned
   model scored AUC 0.54 against 0.74 for TF-IDF, although its synthetic-test numbers looked good.
6. **Perturbation tests.** Pasting a JD's skill list into an unrelated resume raised the shortlist rate from 3% / 7% to 84% / 92%. A reliable model would not move.
7. **Confidence intervals.** Bootstrap over jobs: v1.1.0 vs v1.0.0 on hold-out is -0.011 to +0.010 MAE, i.e. no proven difference.

## 2. How would I find the root cause of incorrect predictions?

Slice, then read. (a) Rank errors by size (`reports/error_candidates.md`); (b) group by industry
(`performance_by_industry.csv`) and by feature value; (c) read raw text and the parsed output
(the UI shows what was extracted); (d) change one thing at a time (`ablation.csv`, robustness probes);
(e) classify each cause as data, parser, feature or model. Findings so far (docs/ERROR_ANALYSIS.md):
label noise (35 of 326 good/strong pairs, 11%, share no required skill), parser bugs (salary text read as skills; fixed),
a seniority shortcut (unrelated resumes scored high; fixed in v1.1.0), and literal skill matching.

## 3. How would I improve performance without more data?

Done and measured: hyper-parameter search with grouped CV; feature design (24 relationship features); **synthetic
negative pairs built by re-pairing existing resumes and JDs** (30% extra pairs cut unrelated shortlists from 4.7% to 2.3%
at equal CV MAE 0.152); rule guardrails that never change the score (external shortlist precision 0.70 -> 0.87).
Proposed: ensemble Ridge + gradient boosting (Ridge ranks better on the external set: Spearman 0.76 vs 0.71),
monotonic constraints on skill-coverage features, cross-encoder re-ranking, and cleaning the 11% doubtful labels.

## 4. How does the solution handle unseen skills, roles and profiles?

- Skills outside the lexicon are not matched literally, but TF-IDF and spaCy-vector similarity features still react to related wording.
- No known skills in the JD or resume produces a warning and a lower-trust flag (`warnings`), and absent information is reported as
  `information_missing`, never as a mismatch.
- Generalisation was tested on 53 JDs never used in training (external set). Industry-level MAE varies (`performance_by_industry.csv`), and
  on real resumes AUC ranges from 0.82 (DevOps) to 0.36 (Legal), so unfamiliar domains are **not** reliably handled today.
- Proposed: sentence-embedding skill matching, an extensible skills file, and an "out-of-distribution" warning when feature values leave the training range.

## 5. How would I monitor performance and detect degradation?

*(proposed, not deployed)* Log inputs and outputs without personal data and track: score distribution and PSI / KS against the training
scores; share of inputs with warnings (no skills found, no experience found); parse success rate; shortlist rate per job category; recruiter
overrides as delayed labels, with weekly precision@k; a frozen set of canary pairs and perturbation probes run on every release
(`scripts/evaluate.py` already computes them); alert when any metric moves beyond its bootstrap interval, then retrain from `scripts/train.py` (data hash and run id are logged in `experiments.csv`).

## 6. Three most significant limitations and how to address them

| # | Limitation | Evidence | Remedy |
|---|---|---|---|
| 1 | Training data is synthetic with noisy labels; poor transfer to real resumes | AUC 0.54 vs TF-IDF 0.74; real resumes about 650 words vs about 200 | Label a few hundred real pairs, train on length-normalised features, evaluate by AUC per job, fall back to TF-IDF ranking until proven |
| 2 | Keyword stuffing and literal skill matching (no recency, proficiency or negation) | Skill-list paste: shortlist 3% / 7% -> 84% / 92%; model leans on skill counts | Require skills to appear in experience / project context, penalise skills-only paragraphs, adversarial training pairs |
| 3 | Rule-based parsing with no hand-labelled accuracy; years and dates inconsistent | JD title missing in 14%, required years in 11%; stated years match dates within 1 year in 22% of synthetic resumes | Hand-label about 100 documents for parser precision / recall, compute experience from dates, add layout-aware PDF extraction / OCR |
