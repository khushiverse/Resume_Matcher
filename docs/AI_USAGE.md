# AI tool usage disclosure

## Tool used

**Claude (Anthropic), used as an AI agent that could write and run code.**

## What the AI did

The AI produced the first complete version of this project:

- searched for and selected the public datasets;
- wrote the source code, tests, web interface and scripts;
- ran data analysis, training, tuning and evaluation;
- proposed the design decisions (features, grouped split, v1.1.0 negatives, guardrails);
- analysed errors and wrote the documentation, including the critical-thinking answers.

## What I did

> **Fill this in truthfully before submitting. Delete the examples that do not apply.**

- [ ] Ran the setup, tests, app and training on my own computer.
- [ ] Read these files: ...
- [ ] Changed: ... (what and why)
- [ ] Verified these results myself: ...
- [ ] Parts I still do not fully understand: ...

## Checks built into the project

- Numbers in the documents come from the files in `reports/`, produced by the scripts.
- Automated tests are in `tests/`.
- Known weaknesses and failed generalization are reported in the README.

## Not used

No large language model is called by the system itself. Scoring runs locally with
scikit-learn and spaCy word vectors.

Note: the third-party pair dataset contains synthetic (generated) resumes and scores.
