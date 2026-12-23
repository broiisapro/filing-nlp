# Guidance in press releases

A second task: does a press release raise, lower or keep the company's own forecast? [Architecture](architecture.md) shows the rest of the project.

**The labels that models are scored by were made by a language model, not a person.** A score on this page is agreement with a language model's labels. It does not show how often a person would agree. So far only two simple baselines are scored. No guidance model has been trained.

## Labels

Each release gets exactly one.

| Label | Meaning |
|---|---|
| `raised` | raises a forecast given before |
| `lowered` | lowers a forecast given before |
| `maintained` | confirms or repeats a forecast given before |
| `initiated` | gives a forecast for a period for the first time |
| `none` | gives no forecast, or only withdraws one |

The full rules are in [`labeling/guidance.py`](../filing_nlp/labeling/guidance.py).

## The test releases and their labels

**The releases.** 300 were drawn from the test releases of 2024 and 2025 before anyone read them. The list is committed in `data/labels/guidance_test_releases.json`.

**Who labelled them.** Two language models each labelled every release, neither seeing the other's answer. Each was given the whole release and the rules, with the prompt in [`release_labels.yaml`](../configs/prompts/release_labels.yaml). Where the two differed, the first of them read the release again with both answers and reasons, and settled it. The labels are in `data/labels/guidance_model_labels.jsonl`, and the saved answers in `recordings/release-labels`. They are for scoring only: nothing is trained or tuned on them.

**How far the two passes agreed.** They gave the same label for 286 of 300 releases (95.3%). Cohen's kappa between them is 0.939 (0.906 to 0.969). The other 14 were settled: 12 as the first pass had it, 2 as the second.

| Label | Releases |
|---|---|
| `raised` | 77 |
| `lowered` | 13 |
| `maintained` | 48 |
| `initiated` | 90 |
| `none` | 72 |

## Scores

Brackets are 95% intervals. The [full comparison](../reports/comparison-guidance.md) has each label.

| Model | Same label as a language model | Kappa | Macro F1 |
|---|---|---|---|
| `most-common`, one fixed answer | 0.300 (0.247 to 0.353) | 0.000 | 0.092 (0.079 to 0.104) |
| `keyword-rule`, wording such as "raises guidance" | 0.633 (0.577 to 0.687) | 0.508 (0.431 to 0.578) | 0.523 (0.478 to 0.566) |

`most-common` gives every release the label that is most common among these labels, so it had to see them. `keyword-rule` was written from releases of the training split and committed with its answers before any of these labels had been looked at. It finds none of the 13 releases labelled `lowered`.

## The steps

| Step | Command | Writes |
|---|---|---|
| 1. Download | `fetch --task guidance` | index pages and releases, in the same folder as the filings |
| 2. Build | `build-corpus --task guidance` | `data/guidance.parquet` |
| 3. Label the test releases | `python -m filing_nlp.llm.release_labels`, as its [docstring](../filing_nlp/llm/release_labels.py) says | `data/labels/guidance_model_labels.jsonl`, committed |
| 4. Silver labels to train on | `predict-llm --task guidance --split train --out data/guidance-silver.parquet` | up to 3,000 labels |
| 5. Train | `train --config configs/train-guidance.yaml` | `artifacts/guidance-model` |
| 6. Predict | `predict --model artifacts/guidance-model --corpus data/guidance.parquet --out preds/ft-guidance.parquet` | labels for the test releases |
| 7. A prompt-only baseline | `predict-llm --task guidance --out preds/llm-silver.parquet` | labels for the 300 releases |
| 8. Score | `eval --task guidance --models most-common,keyword-rule` | `reports/comparison-guidance.md` and JSON files |

Steps 4 to 7 have not been run. Once steps 6 and 7 have written predictions, add `ft-guidance` and `llm-silver` to `--models` in step 8.

To score against a person's labels instead, label the listed releases with `label-tool --out data/labels/guidance_person_labels.jsonl` and pass that file to `eval` as `--labels`.

Step 1 needs a network connection and `SEC_USER_AGENT`. Steps 4 and 7 replay recorded answers by default, and there are none, so they need `--mode live` with `--max-calls`, `LLM_BASE_URL`, `LLM_MODEL` and `LLM_API_KEY`. Step 5 downloads ModernBERT-base.

These commands need no network and no key. They build the ten committed releases and label seven of them with a fixed answer that comes from no model, score the two baselines against the committed labels, and test every step on committed or made-up releases.

```bash
uv run filing-nlp fetch --task guidance --offline
uv run filing-nlp build-corpus --task guidance --offline --out data/fx
uv run filing-nlp predict-llm --task guidance --split train --mode mock --corpus data/fx/guidance.parquet --out data/fx/silver.parquet
uv run filing-nlp eval --task guidance --models most-common,keyword-rule --out data/fx/reports
uv run pytest -q tests/test_corpus_guidance.py tests/test_labeling.py tests/test_llm_silver.py tests/test_finetune_guidance.py tests/test_eval_guidance.py
```

The `eval` line scores the committed labels, so it adds two lines to `reports/test-evaluations.jsonl` in your copy. They repeat runs that are already listed there, so do not commit them.

## How it works

**Releases.** They come from the filings of the 8-K corpus that report results (item 2.02). The release is exhibit 99.1, or the first exhibit 99, found on the filing's index page. Splits, held-out companies and the removal of repeated texts work as for the [corpus](corpus.md). Headings are not removed, because they do not give this label away.

**Silver labels.** These are labels to train on, from a language model, on releases from before 2024 only, so none of them can be a test release. A long release is cut to its start and its passages about the outlook. Answers to train on are kept in `recordings/guidance`, those of the prompt-only baseline in `recordings/guidance-test-releases`. A command in `LLM_COMMAND` is refused here: training on a model's answers needs a provider whose terms allow it.

**Training.** The base model is the one used for the 8-K labels, with one answer out of five and up to 1,024 tokens of an excerpt cut in the same way. The listed test releases are left out, by accession number and by text, and training stops if the list is missing. A model trained on made-up labels must have `made-up` in its folder's name, and its predictions are called `ft-guidance-made-up`.

**Scores.** The same label (accuracy), Cohen's kappa, macro F1 and F1 per label, with 95% intervals from redraws of the releases. No answer counts as wrong. Each report says who made the labels. Each run on real releases goes into the [ledger](evaluation.md#the-ledger-and-practice-runs).

## Known limits

- A score is agreement with a language model's labels, not with a person's. No person has checked them.
- The reading that settled the 14 disagreements was by the model of the first pass, so it was judging its own answers.
- Both labelling models have the same maker and can make the same mistakes. High agreement between them does not show that the labels are right.
- Only 13 of the 300 releases are labelled `lowered`, so its F1 is rough, and macro F1 counts it as much as the others.
- The settings in `configs/train-guidance.yaml` are not tuned. The test labels must not be used to tune them.
- Scanned releases and exhibits that are not HTML or text are left out.
- The guidance model would read an excerpt. A forecast that the keywords miss is not seen in a long release.
- `errors`, `export-onnx`, `serve`, `bench` and `--long-docs chunk` do not work with a guidance model.
