# Critical thinking questions

## 1. Why did you choose this approach?

There are only 815 labelled pairs. That is far too few to train a deep model from scratch, so
I turned each pair into 24 relationship features and used a classical model. It trains in
minutes on a CPU, can be inspected, and also produces the explanation (matched and missing
skills) that a recruiter needs. I compared it with a TF-IDF baseline so that every extra piece
had to justify itself.

## 2. Weakest part of the system?

The training data. Resumes and scores are synthetic and some labels contradict the text. The
visible symptom is that the model does not transfer to real resumes (AUC 0.54 against 0.74 for
simple TF-IDF). The second weakness is literal skill matching.

## 3. If accuracy drops after deployment, how would you debug it?

1. Confirm the drop on freshly labelled samples, with the same metric.
2. Check inputs first: PDF extraction failures, empty sections, new layouts, languages.
3. Check parsing rates: how often are skills, years or titles missing compared with before?
4. Check drift: distribution of document length, each feature, the score and the shortlist rate.
5. Slice errors by industry, seniority and resume source.
6. Check changes: code, model version, library versions (`models/*/metadata.json`).
7. Replay a fixed "golden set" through the old and new versions to locate the change.
8. Roll back to the previous model version if needed, then fix and retrain.

## 4. How would you handle completely new job domains?

- The text and similarity features still work; the skill dictionary will not know the new
  terms, so skills show "N/A" or very few, and the system warns.
- Short term: add skills (or import a taxonomy such as ESCO) and rely more on text similarity.
- Collect 100-200 human-labelled pairs from the domain and evaluate before enabling it.
- Retrain with them; report that domain separately. Until then, send results to manual review.

## 5. 100,000 resumes?

Measured on a 2-core CPU machine, one process: about 20 ms per short synthetic resume and
52 ms per real resume, including parsing. 100,000 real resumes for one job is therefore about
**85-90 minutes**. Too slow for interactive use. I would:

1. Parse each resume once and store skills, years, education and vectors.
2. Stage 1: cheap retrieval (required-skill index plus vector search) down to about 500.
3. Stage 2: run the model only on those.
4. Process in parallel workers with a queue; batch the vector operations.
5. Monitor how often good candidates are lost in stage 1 (recall@500).

## 6. How would you prevent over-reliance on keyword matching?

Already: semantic features (LSA, word vectors), experience and seniority features, a TF-IDF
baseline for comparison, and ablation (removing the skill group changes CV MAE only from 0.157
to 0.164).

**It is not enough:** pasting the JD's skills into an unrelated resume gets it shortlisted
84-92% of the time. Next: credit a skill only with evidence in a job entry, use recency and
duration, compare requirement sentences with experience sentences using sentence embeddings,
add keyword-stuffed negatives to training, flag unusual skill lists, and keep human review.

## 7. How do you know your model generalizes?

I know where it does and does not.

- Unseen job descriptions, same generator: yes (MAE 0.154 against 0.208 baseline; the 95%
  interval of the difference excludes zero).
- A second file with shorter, harder resumes: partly (MAE 0.190 against 0.228; Ridge ranks
  better there).
- Real resumes: **no** (AUC 0.54).

So I would not claim it generalizes to real use.

## 8. With one additional month?

| Week | Work |
|---|---|
| 1 | Collect consented or properly licensed real resumes; label 500 pairs with two raters; measure agreement |
| 2 | Sentence-transformer features and a fine-tuned cross-encoder; compare on the real test set |
| 3 | Better parsing (NER, skill taxonomy, hierarchy), measured against hand labels; evidence-based skill scoring |
| 4 | Fairness audit, monitoring, API with tests, Docker, documentation |

## Other considerations

- **Bias and ethics:** names and location lines are removed, but writing style, career gaps,
  school names and dates can still act as proxies. Hiring tools are legally sensitive in many
  places. Human decision and an audit are required.
- **Privacy:** resumes are processed in memory by the app and not saved by this code.
