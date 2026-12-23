# Evaluation

This part scores the models on the same filings, compares them and lists their mistakes. For where it sits in the project, see [Architecture](architecture.md).

## What it does

- `filing-nlp eval` reads one predictions file per model. It writes a JSON report per model and a Markdown page that puts the models side by side.
- `filing-nlp errors` lists each model's most confident mistakes and counts which labels get confused.
- Every real scoring of the test split is recorded in a file, called the ledger ([repeat checks](#the-ledger-and-practice-runs) in separate clones are not).

The results on the real test split are in the [model comparison](../reports/comparison.md) and in [what the models get wrong](../reports/errors.md). `eval --task guidance` is described with the [guidance task](guidance.md): its [scores](../reports/comparison-guidance.md) are agreement with labels that a language model made, not a person. And `ask-eval` with [search](search.md).

The code is in `filing_nlp/eval` and `filing_nlp/analysis`. Neither command calls the LLM. The only model they train is the TF-IDF baseline.

## How it works

### The predictions file

A model is named after its file, `preds/<name>.parquet`, and its `model` column must say the same. The shape is defined in `filing_nlp/schemas.py` and checked on every read and write.

| Column | Content |
|---|---|
| `accession` | SEC's filing number, such as `0000320193-24-000001`, at most once per file |
| `model`, `model_version` | non-empty text, one value per file |
| `split` | `train`, `validation` or `test` |
| `abstained` | true if the model gave no usable answer |
| `prob_<label>` | one float from 0 to 1 per label, in the order of `configs/labels.yaml` |

No nulls and no other columns are allowed. `preds/<name>.thresholds.json` gives every label a number from 0 to 1. A label counts as yes when its probability is at or above that number. An abstention predicts no label.

The file must cover exactly the corpus filings of the chosen split. A missing or extra filing stops the run.

### Thresholds

`eval` does not tune thresholds. It reads them from the file. If every probability in the split is 0 or 1, the model counts as yes-or-no, and 0.5 is used when there is no file. Any other model needs the file.

`tune_thresholds` is what the TF-IDF baseline and fine-tuning use to make that file. It accepts validation filings only. For each label it keeps the cut with the best F1. Ties go to the cut nearest 0.5. A label with no positive validation filing gets 0.5.

### Scores and intervals

- Macro F1, micro F1, micro precision and recall, and the share of filings with all labels right.
- Precision, recall, F1 and counts for each label. A label with no filings and no predictions scores F1 = 0.
- Calibration error over 15 equal-width bins, per label and averaged. Abstentions are left out. It is "not applicable" to a yes-or-no model.

Everything is computed twice: for all companies, and for the held-out companies, which are never in train. The reports call these unseen companies.

Macro F1, micro F1 and all-labels-right get 95% intervals from 1,000 redraws of the filings (seed 13 unless `--seed` is given). To compare two models, both are scored on the same redraws. The later name in `--models` has the earlier one subtracted from it. The comparison page shows the differences in macro and micro F1. It names a winner only if the interval of the difference leaves out zero.

### Scoring a sample

Live answers of the LLM baseline can cost money, so it can be scored on part of a split, with `--sample-from llm`. The committed answers cover the whole test split and need no sample. [Try it](#try-it) has the two commands.

`predict-llm --limit N` does not take the first N filings. It takes a sample with unseen companies and each label in about the split's proportions, the same one for the same `--seed`. With `--sample-from llm`, every model is scored on those filings. The report files have `sample-<N>` in their names and say what they are. Without the option, a model with filings missing is refused. It cannot be used together with `--limit`, and `errors` does not take it. The intervals cover the chance in drawing a random sample, not a sample picked to favour some kinds of filing.

### TF-IDF inside `eval`

A name such as `tfidf-first-200` is the same baseline reading only the first 200 characters of each text. If it does nearly as well as `tfidf`, something in the text is giving the labels away. Neither is read from disk. It is trained on the train filings, its thresholds are tuned on validation, and `preds/tfidf.parquet` and its thresholds file are overwritten. `errors` does the same. It uses words and word pairs, with one logistic regression per label. Its version is a hash of its settings, the scikit-learn version and the train and validation filings.

### The ledger and practice runs

A real run on the test split appends one line per model to `reports/test-evaluations.jsonl`, before any score is written. The line holds the time, model, version, corpus hash, number of filings, git commit and whether there were uncommitted changes. The `eval` reports say how many times each model has been scored. Repeat runs of already scored versions in a separate clone, made to see that the figures come out the same, are not listed. A version that has not been scored before is always recorded. `eval --task guidance` records its runs in the same file, with the hash of the labels and the number of releases.

A run is a practice run when every filing in the split is one of those listed in `tests/fixtures/sec/accessions.txt`. Practice runs are not recorded. Their file names contain `-practice`, which git ignores under `reports/`.

`errors` on real test filings refuses a model unless the ledger has a run of its name, version and corpus hash on every filing of the split. A run cut short with `--limit` does not count.

### Notes on a model

If the `--out` folder has an `about-<name>.md`, the comparison page includes it. The file must name the version that is being scored, or it is left out.

### Error analysis

A mistake is one label of one filing, either added or missed. Confidence is the distance from the threshold, scaled from 0 (at it) to 1 (as far as possible). Each listed mistake shows the company, a link to the filing, the true and predicted labels and the first 300 characters of the cleaned text. For each missed label, the report counts the labels wrongly added to the same filing. A yes-or-no model's mistakes are all equally confident, so its list is a fixed random pick. Abstentions are counted apart and are not mistakes.

`python -m filing_nlp.analysis.sections` compares the labels with the item headings printed in the filings. It counts how many labels have no heading, only a reference to another item, or a section in the part of a long filing that the encoder skips. It needs the downloaded filings, a model folder and predictions.

`python -m filing_nlp.analysis.versions` compares versions of the encoder filing by filing: how many filings get other labels than the main model gives them, and which labels are missed or wrongly added, apart for long filings. It reads finished predictions and records nothing in the ledger. It refuses a model that `eval` has not scored on that split.

## Why

- **Validation-only thresholds.** Tuning on test filings would flatter the test score. Probabilities on training filings are too confident.
- **A ledger.** Looking at the test score again and again is a way of choosing a model. The record makes each look visible.
- **Retraining TF-IDF.** It takes little time, and its file cannot be left over from another corpus.
- **Abstentions stay in.** Dropping unanswered filings would flatter the model that skipped them.
- **Scaled confidence.** Thresholds differ between labels. A label missed at 0.09 against a threshold of 0.1 was nearly given.

## Interfaces

### Try it

These commands run from the root of a fresh clone. They need [uv](https://docs.astral.sh/uv/) and no key. The filings are the ones committed for tests, so the numbers say nothing about model quality. The saved replies used here for the LLM baseline are made up.

```bash
uv run filing-nlp build-corpus --offline --fixtures tests/fixtures/sec --out data/fx
uv run filing-nlp predict-llm --mode recorded --recordings tests/fixtures/llm/events --corpus data/fx/corpus.parquet --out preds/llm.parquet
uv run filing-nlp eval --models tfidf,tfidf-first-200,llm,ft --corpus data/fx/corpus.parquet
uv run filing-nlp errors --models tfidf,llm --corpus data/fx/corpus.parquet --limit 10
# Score a sample: the LLM baseline answers 5 filings, and both models are scored on those
uv run filing-nlp predict-llm --mode recorded --recordings tests/fixtures/llm/events --corpus data/fx/corpus.parquet --limit 5 --out preds/sample/llm.parquet
uv run filing-nlp eval --models tfidf,llm --corpus data/fx/corpus.parquet --preds preds/sample --sample-from llm
```

No `ft` predictions exist at this point, so the comparison page shows that model as pending.

### Options

| Option | Default | `eval` | `errors` |
|---|---|---|---|
| `--models` | required | comma-separated names: lower-case letters, digits, hyphens | same |
| `--corpus` | `data/corpus.parquet` | corpus to score against | same |
| `--split` | `test` | `train`, `validation` or `test` | same |
| `--preds` | `preds` | folder of predictions | same |
| `--out` | `reports` | folder for reports | same |
| `--limit` | none | score only the first N filings of the split | mistakes to list (50 if not given) |
| `--sample-from` | none | a model in `--models`: score every model on only the filings it has answers for | not an option |
| `--seed` | 13 | seed for the redraws | accepted, not used |
| `--task` | `events` | `guidance` scores press releases against labels that a language model made | not an option |
| `--labels` | the committed file | labels of the listed test releases, for `guidance`; not used otherwise | not an option |
| `--mode`, `--max-calls` | | accepted, not used (`--mode live` still asks for `--max-calls`) | not options |
| `--device` | | accepted, not used | accepted, not used |

Exit codes are 0 for success, 1 for a failed run and 2 for wrong usage. `eval` also exits 1 when a `-onnx` model and its original are both named and the copy's macro F1 is 1.0 point or more lower.

### Files

Both commands read the corpus, `preds/<name>.parquet` and `preds/<name>.thresholds.json`. A model without a predictions file is reported as pending and skipped. If none has one, the run fails.

| Written by | File |
|---|---|
| `eval` | `eval-<name>.json`: scores, thresholds, version, corpus hash, commit |
| `eval` | `comparison.md`: tables, and the differences between models |
| `eval` | one line per model in `reports/test-evaluations.jsonl`, on real test runs |
| both | `preds/tfidf.parquet` and its thresholds, when `tfidf` is named |
| `errors` | `errors-<name>.json` and `errors-<name>.md` |
| `analysis.sections` | `label-checks.json` |
| `analysis.versions` | `long-filings.json` |
| `eval --task guidance` | `eval-guidance-<name>.json`, `guidance-labels.json`, `comparison-guidance.md` |

File names gain `-train` or `-validation`, then `-practice`, then, for `eval`, `-first-N` or `-sample-N` as they apply.

### Main functions

All are in `filing_nlp`. The commands start at `run(args)` in `eval/report.py` and `analysis/errors.py`.

| Function | Does |
|---|---|
| `schemas.read_predictions`, `write_predictions` | read and write a checked predictions file |
| `eval.candidates.load_candidate` | load one model's answers and thresholds |
| `eval.rows.scored_rows` | line predictions up with the corpus by accession |
| `eval.thresholds.tune_thresholds` | choose thresholds on validation filings |
| `eval.metrics.score`, `bootstrap_intervals`, `paired_differences`, `calibration_errors` | the numbers |
| `eval.comparison.render` | the Markdown comparison |
| `eval.ledger.record`, `runs`, `was_scored`, `is_practice` | the test-set record |
| `analysis.errors.error_report`, `render` | the mistake report |
| `models.tfidf.run_baseline` | train, predict every split and save |

## Known limits

- Redraws treat filings as independent, although one company can have several. Nothing corrects for comparing many pairs of models.
- A redraw that lacks a rare label, and predicts it nowhere, scores it 0. This can pull a macro F1 interval low.
- Nothing ties a predictions file to the corpus text. Only accessions and splits are matched, so a file made from an older text of the same filings is accepted.
- `eval` cannot tell how a thresholds file was made.
- The ledger is a record, not a lock. It is a plain local file. It does not hash predictions or thresholds, so a change that keeps the version looks like the same model.
- Made-up LLM baseline replies show only in the version name, which starts with `llm-made-up`.
