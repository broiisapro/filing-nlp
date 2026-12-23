# Guidance in press releases

A second task: does a press release raise, lower or keep the company's own forecast? **There are no results yet.** The code is there, but no release has been labelled by hand, no language model has given labels, and no guidance model has been trained. [Architecture](architecture.md) shows the rest of the project.

## Labels

Each release gets exactly one.

| Label | Meaning |
|---|---|
| `raised` | raises a forecast given before |
| `lowered` | lowers a forecast given before |
| `maintained` | confirms or repeats a forecast given before |
| `initiated` | gives a forecast for a period for the first time |
| `none` | gives no forecast, or only withdraws one |

The full rules are in [`labeling/guidance.py`](../filing_nlp/labeling/guidance.py). The prompt has them too.

## The steps

| Step | Command | Writes |
|---|---|---|
| 1. Download | `fetch --task guidance` | index pages and releases, in the same folder as the filings |
| 2. Build | `build-corpus --task guidance` | `data/guidance.parquet` |
| 3. Label by hand | `label-tool --out data/labels/guidance_gold.jsonl` | one line per answer |
| 4. Silver labels to train on | `predict-llm --task guidance --split train --out data/guidance-silver.parquet` | up to 3,000 labels |
| 5. Train | `train --config configs/train-guidance.yaml` | `artifacts/guidance-model` |
| 6. Predict | `predict --model artifacts/guidance-model --corpus data/guidance.parquet --out preds/ft-guidance.parquet` | labels for the test releases |
| 7. Silver labels to compare | `predict-llm --task guidance --out preds/llm-silver.parquet` | labels for the releases drawn for step 3 |
| 8. Score | `eval --task guidance --gold data/labels/guidance_gold.jsonl --models llm-silver,ft-guidance` | `reports/comparison-guidance.md` and a JSON file per model |

None of these runs in full in a fresh clone. Step 1 needs a network connection and `SEC_USER_AGENT`. Steps 4 and 7 replay recorded answers by default, and there are none, so they need `--mode live` with `--max-calls`, `LLM_BASE_URL`, `LLM_MODEL` and `LLM_API_KEY`. Step 5 downloads ModernBERT-base.

These commands need no network and no key. They build the ten committed releases and label seven of them with a fixed answer that comes from no model. The tests then run every step on committed or made-up releases.

```bash
uv run filing-nlp fetch --task guidance --offline
uv run filing-nlp build-corpus --task guidance --offline --out data/fx
uv run filing-nlp predict-llm --task guidance --split train --mode mock --corpus data/fx/guidance.parquet --out data/fx/silver.parquet
uv run pytest -q tests/test_corpus_guidance.py tests/test_labeling.py tests/test_llm_silver.py tests/test_finetune_guidance.py tests/test_eval_guidance.py
```

## How it works

**Releases.** They come from the filings of the 8-K corpus that report results (item 2.02). The release is exhibit 99.1, or the first exhibit 99, found on the filing's index page. Splits, held-out companies and the removal of repeated texts work as for the [corpus](corpus.md). Headings are not removed, because they do not give this label away.

**Labelling by hand.** The 300 releases to label were drawn from the test releases of 2024 and 2025 before anyone read them. The list is committed in `data/labels/guidance_gold.sample.json`. The tool shows the start of a release and the places that mention a forecast, and suggests no label. Every answer is saved at once, so it can be closed at any time. It stops if a text on the list has changed.

**Silver labels.** The language model labels releases from before 2024 only, so none can be in the hand-labelled set. A long release is cut to its start and its passages about the outlook. Answers to train on are kept in `recordings/guidance`, the others in `recordings/guidance-gold`. A command in `LLM_COMMAND` is refused here: training on a model's answers needs a provider whose terms allow it.

**Training.** The base model is the one used for the 8-K labels, with one answer out of five and up to 1,024 tokens of an excerpt cut in the same way. Releases on the hand-labelled list are left out, by accession number and by text, and training stops if the list is missing. A model trained on made-up labels must have `made-up` in its folder's name, and its predictions are called `ft-guidance-made-up`.

**Scores.** The same label (accuracy), Cohen's kappa, macro F1 and F1 per label, with 95% intervals from redraws of the releases. No answer counts as wrong. An unfinished set can be scored if the releases were labelled in order. Each run on real releases goes into the [ledger](evaluation.md#the-ledger-and-practice-runs).

## Known limits

- The settings in `configs/train-guidance.yaml` are not tuned, because there are no real labels to tune on.
- The labels by hand will be one person's reading.
- Scanned releases and exhibits that are not HTML or text are left out.
- The model reads an excerpt. A forecast that the keywords miss is not seen in a long release.
- `errors`, `export-onnx`, `serve`, `bench` and `--long-docs chunk` do not work with a guidance model.
