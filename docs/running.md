# Running the project

For anyone working on this repository, starting from nothing. Every command runs from the root of a clone. The other pages explain how the parts work; this one says what to get, what to type and what to expect.

**The minimum, to classify filings with the published model:** git, uv, the packages and one model. That is about 2.1 GB, no account and no key. Do [Set up](#set-up), [Get the models](#get-the-models) (the first one) and [Start the API](#start-the-api).

Times and sizes on this page were measured on an Apple M5 with 32 GB, on a fast connection.

## What to download

| What | From | Size | Goes to | Needed for | Required? |
|---|---|---|---|---|---|
| This repository | GitHub | 15 MB | your clone | everything | yes |
| Python 3.12 and the packages | `uv sync` | 1.5 GB | `.venv` | everything | yes |
| 8-K topic model | [Hugging Face](https://huggingface.co/broiisapro/filing-nlp-8k-topics) | 0.6 GB | `artifacts/model` | API, web page, predictions | for real answers |
| Guidance model | [Hugging Face](https://huggingface.co/broiisapro/filing-nlp-guidance) | 0.6 GB | `artifacts/guidance-model` | labelling press releases | optional |
| 8-K filings | SEC, `fetch` | 1.3 GB, 38,000 files with the next row | `data/raw` | the corpus, training, scoring | optional |
| Press releases | SEC, `fetch --task guidance` | 4.6 GB | `data/raw` | the guidance corpus, training | optional |
| ModernBERT-base | Hugging Face, by itself on the first `train` | 0.6 GB | Hugging Face cache | training | optional |
| bge-small-en-v1.5 | Hugging Face, by itself on the first `index` | 0.1 GB | Hugging Face cache | search | optional |

## What to set up

| What | Needed for |
|---|---|
| Apple-silicon Mac or Linux | everything; the lock file covers no other system |
| git and [uv](https://docs.astral.sh/uv/) | everything; uv fetches Python 3.12 |
| `SEC_USER_AGENT`: your own name and email address, which SEC asks for | `fetch`, and asking the API for a filing that is not saved |
| `LLM_BASE_URL`, `LLM_MODEL`, `LLM_API_KEY` | only new answers of the LLM baseline (`--mode live`), which can cost money. The saved answers need none |
| An account | nothing |

| Memory | For |
|---|---|
| 2 GB free | API on the CPU: 1 GB after the first requests, up to 1.8 GB with 32 texts at once |
| 14 GB free | training the 8-K model |
| 18 GB free | training the guidance model |

## Set up

```bash
git clone https://github.com/broiisapro/filing-nlp.git
cd filing-nlp
uv sync --frozen
```

On an Apple-silicon Mac, name the Python, so that uv cannot pick one built for Intel:

```bash
uv sync --frozen --python cpython-3.12-macos-aarch64-none
```

## Check that it works

No network, no key, no model. About 2 to 4 minutes in all.

```bash
uv run ruff check . && uv run ruff format --check .
uv run mypy filing_nlp
uv run pytest -q
uv run python scripts/readme_numbers.py --check
```

`./scripts/check_offline.sh` runs these and then a small build and scoring. A pull request has to pass the same checks.

## Get the models

```bash
uv run hf download broiisapro/filing-nlp-8k-topics --local-dir artifacts/model
uv run hf download broiisapro/filing-nlp-guidance --local-dir artifacts/guidance-model
```

A warning about unauthenticated requests is normal. If a download breaks, the [README](../README.md#try-it) has a line that resumes it.

## Start the API

```bash
uv run filing-nlp serve --model artifacts/model --data tests/fixtures/sec &
until curl -fsS localhost:8080/health; do sleep 1; done
```

It is ready after about 20 seconds; until then `curl` says that it could not connect. Then classify two texts:

```bash
curl -fsS -X POST localhost:8080/classify -H 'content-type: application/json' -d @tests/fixtures/classify_request.json
```

The answer, shortened. The first text is about quarterly results, the second about an officer leaving:

```json
{"model_version": "ft-1f059078fd2e",
 "results": [
  {"accession": null, "probabilities": {"item_2_02": 0.950, "...": 0.0}, "labels": ["item_2_02"], "text": "On May 1, 2025, ..."},
  {"accession": null, "probabilities": {"item_5_02": 0.9996, "...": 0.0}, "labels": ["item_5_02"], "text": "On June 3, 2025, ..."}]}
```

[`labels.yaml`](../configs/labels.yaml) says what each label means.

## Classify one filing

With the API still running, by accession number. This filing is in the repository, so SEC is not asked, and the answer is `"labels":["other"]`. The last line stops the server:

```bash
curl -fsS -X POST localhost:8080/classify -H 'content-type: application/json' -d '{"accessions": ["0000004977-20-000088"]}'
pkill -f '[f]iling-nlp serve'
```

For any other 8-K, start the server with `--data data` in place of `--data tests/fixtures/sec` and with `SEC_USER_AGENT` set. It is then downloaded into `data`. [Serving](serving.md) has the web page, the limits and the error codes.

The API does not take the guidance model. For one press release, use Python:

```bash
uv run python -c '
from filing_nlp.models.predict import GuidancePredictor
model = GuidancePredictor("artifacts/guidance-model")
print(model.predict(["Example Corp. raises its full-year 2025 revenue guidance to $5.2 billion from $5.0 billion."]))'
```

It prints `['raised']`.

## Work on the committed filings

The repository has 50 filings and ten press releases for trials. These build both small tables and label them with the published models, in under a minute:

```bash
uv run filing-nlp build-corpus --offline --out data/fx
uv run filing-nlp build-corpus --task guidance --offline --out data/fx
uv run filing-nlp predict --model artifacts/model --corpus data/fx/corpus.parquet --split all --out preds/fx/ft.parquet
uv run filing-nlp predict --model artifacts/guidance-model --corpus data/fx/guidance.parquet --split all --out preds/fx/ft-guidance.parquet
```

Always give `--out data/fx` with `--offline`. Without it, the small table replaces `data/corpus.parquet`.

## Score from the saved answers

The labels of the 300 guidance test releases and the answers of the model and of the keyword rule are in `data/labels`. Nothing has to be downloaded:

```bash
uv run filing-nlp eval --task guidance --models most-common,keyword-rule --out data/fx/reports
uv run pytest -q tests/test_eval_guidance.py -k committed_report
git checkout reports/test-evaluations.jsonl
```

The first line scores the two baselines (macro F1 0.092 and 0.523). The test works out every published guidance score again, the trained model's included, and fails if one differs. The last line takes back the two entries that the first adds to the [ledger](evaluation.md#the-ledger-and-practice-runs), because those runs are already in it.

The 8-K scores need the full corpus, because its labels are not in the repository.

## The long path: from SEC to a trained model

About 2.5 hours of downloading and an hour of training for each model. You need 12 GB of free disk.

### 1. Download

```bash
export SEC_USER_AGENT="Your Name you@example.com"
uv run filing-nlp fetch
uv run filing-nlp fetch --task guidance
```

| Step | Time | Size |
|---|---|---|
| `fetch` | about 95 minutes | 1.3 GB |
| `fetch --task guidance` | about 60 minutes | 4.6 GB |

Try `fetch --limit 2 --out data/trial` first: 2 companies, under a minute. The speed is held below SEC's limit, so a faster connection does not help much. If it stops, run the same line again and it goes on.

### 2. Build the tables

```bash
uv run filing-nlp build-corpus
uv run filing-nlp build-corpus --task guidance
```

| File | Time | Rows | SHA-256 of the published one |
|---|---|---|---|
| `data/corpus.parquet` | 1 minute | 20,827 filings | `9a89eb9dbfd030583421851f74e36a742a0a6518b0071d8a2cb68c4f4aa1f46a` |
| `data/guidance.parquet` | 2 minutes | 7,359 releases | `d2702735fdb4d5c8d0bc2ad7756072ae4a3f4a3d7a97baf6e7b7f4105caf1da4` |

Each build prints its hash. If yours is the same, you have exactly the data behind the published scores.

### 3. Train

```bash
uv run filing-nlp train --config configs/train.yaml --out artifacts/my-model
uv run filing-nlp predict-llm --task guidance --split train --out data/guidance-silver.parquet
uv run filing-nlp train --config configs/train-guidance.yaml --out artifacts/my-guidance-model
```

The second line writes the 3,000 training labels for the guidance model from the answers saved in the repository; it asks no model. Each `train` takes about an hour on the GPU of an Apple M5. There is no CUDA support, so on Linux it runs on the CPU and takes far longer. `--limit 8 --out artifacts/trial-model` on the first line is a trial of under a minute.

### 4. Predict and score

```bash
uv run filing-nlp predict --model artifacts/my-model --out preds/ft.parquet
uv run filing-nlp predict-llm --out preds/llm.parquet
uv run filing-nlp eval --models tfidf,llm,ft --out artifacts/reports
```

About 5 minutes, most of it the first line. `predict-llm` replays saved answers. `eval` adds a line for each model to `reports/test-evaluations.jsonl`. That is on purpose: the test filings are for a final score, not for choosing settings. Use `--split validation` with both `predict` and `eval` while you are still choosing.

The predictions behind the published scores are attached to [release v1.0.0](https://github.com/broiisapro/filing-nlp/releases/tag/v1.0.0). For the guidance task, [its page](guidance.md#the-steps) has the matching lines.

### 5. Export and search

```bash
uv run filing-nlp export-onnx --model artifacts/model --out artifacts/model-onnx-int8 --int8
uv run filing-nlp index
uv run filing-nlp ask "Which airline took federal payroll aid?"
```

The export takes about half a minute and writes about 150 MB. Building the index takes about 7 minutes and writes 161 MB to `artifacts/index`. `ask` needs the index and the corpus.

## What comes out the same again

| Step | Same every time? |
|---|---|
| Build, from the same downloaded files | Yes, byte for byte |
| Download, from SEC | The old filings should be the same, but SEC can correct or remove one. Compare the hashes above |
| Saved answers of the LLM baseline and the training labels | Yes, they are replayed. They stop working if the prompt or the text changes |
| New answers of the LLM baseline | No, a hosted model can answer differently |
| Training | No, not on an Apple GPU. A repeat gave 0.849 macro F1 on validation, the published model 0.856 |
| ONNX export | Yes on one machine with the same packages. The scored int8 export is older and [can't be made again](../benchmarks/onnx.md#which-export-the-scores-belong-to) |

So the published scores belong to the two published models, not to one that you train.

## Common problems

| What you see | What to do |
|---|---|
| `uv sync` says the platform is not compatible | uv picked a Python for Intel Macs. Use the second line under [Set up](#set-up) |
| `SEC_USER_AGENT is not set` | Set it to your own name and email address |
| SEC refuses with 403 | Check that `SEC_USER_AGENT` holds a real name and address, wait, and run the same line again |
| `curl` cannot connect to the API | The model is still loading. Wait for `/health` |
| The address is already in use | Another program has port 8080, perhaps an API that was not stopped: `pkill -f '[f]iling-nlp serve'` stops it. Add `--port 8081` to `serve` and use it in the addresses |
| A `.env` file seems to be ignored | It is read only with `uv run --env-file .env ...` |
| `train` or `export-onnx` will not write its folder | They never replace a folder. Give another `--out` |
| `predict-llm` says that filings still have no answer | The saved answers fit the full corpus only, not a small one |
| `reports/test-evaluations.jsonl` has changed | You ran `eval` on test data. Take it back with `git checkout` if the run was a repeat |
| Out of memory while training | Close other programs. The settings that matter are `batch_size` and `accumulation_steps` in the config |
