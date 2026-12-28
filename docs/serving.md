# Serving and speed

This part puts a model behind a small HTTP API and measures how fast it answers. [Architecture](architecture.md) shows where it sits in the project.

## What it does

- `serve` answers `POST /classify` for pasted texts, or for filings named by accession number.
- `bench` times the model on filings of real length.

A web page (Streamlit) does the same for one text or one filing at a time.

## How it works

**One model, loaded once.** `--model` takes a saved model folder, its [ONNX export](models.md#long-filings-and-onnx) or `stub`. The stub gives every text the same answer, "earnings results", so the API can be tried without training anything. Weights load from safetensors or ONNX files only. A model that cannot be loaded stops the command before the server starts.

**The same cleaning as the corpus.** A pasted text goes through `clean_text`, and a filing's HTML through `clean_html`, so the model sees input shaped like what it learned from. Item headings in your text are removed. If nothing is left, the answer has no probabilities and no labels. The reply includes the cleaned text.

**Filings by accession number.** An accession number does not say which company it belongs to. The server searches the saved company lists first, then asks SEC for the sender's list and for the companies in `configs/universe.csv`. Downloaded files are saved in the `--data` folder and not asked for again. Only 8-K filings are answered.

**Limits on requests.** A request holds 1 to 32 texts or 1 to 32 accession numbers, not both. A text has at most 50,000 characters and the whole body at most 1 MiB. An accession number must match its pattern before any address is built from it. Error messages do not repeat what was sent and do not show paths on the server.

| Status | Meaning |
|---|---|
| 200 | Answered, one result per item, in the order asked |
| 404 | No such filing among the companies searched |
| 413 | A text or the body is too large |
| 422 | The request cannot be used |
| 503 | SEC or the saved files cannot be used just now |
| 500 | Something else failed; the server's log has the error |

**ONNX exports get smaller groups.** `serve` gives an ONNX export, int8 or not, at most 8 filings at a time. A request may still hold 32. The reason is the int8 model, whose memory grows steeply with the number of filings it holds at once: with requests of 32, its server needs up to about 2.1 GB. An int8 answer can also shift a little with the filings beside it. On 40 validation filings, a probability moved by up to 0.028 between one filing at a time and groups of 8, and one filing got different labels.

**Benchmark.** `bench` samples up to 200 test filings and times calls of the model at batch sizes 1 and 32, at least 20 calls each, after three calls that are thrown away. It records the machine, the library versions and how busy the machine was. It gives an ONNX export a batch in groups of 8, as `serve` does, and the report says how many filings the model got at once. For a model that `serve` can open, it also records the peak memory of a server process that loaded it and answered the same filings. `--model tfidf` times the TF-IDF baseline, which is fitted from the corpus first; the fitting is not timed.

## Why

- **One cleaning function** for training and serving: a second copy would drift, and headings would reach the model.
- **A stub model** lets the API and the benchmark be tested with no weights.
- **Size limits** keep one request from holding the server.
- **The machine is in the report** because a time without it means little.

## Interfaces

### Try it

These run from the root of a fresh clone. They need no key, no model and no network access to SEC.

```bash
uv run filing-nlp serve --model stub &
sleep 10
curl -fsS localhost:8080/health
curl -fsS localhost:8080/model
curl -fsS -X POST localhost:8080/classify -H 'content-type: application/json' -d @tests/fixtures/classify_request.json
pkill -f '[f]iling-nlp serve'
```

Then time the stub. The numbers show only that the benchmark works.

```bash
uv run filing-nlp build-corpus --offline --fixtures tests/fixtures/sec --out data/fx
uv run filing-nlp bench --model stub --corpus data/fx/corpus.parquet --out artifacts/reports
```

With a trained model, give its folder to `--model` in place of `stub`. The published model [can be downloaded](models.md#the-model-folder) to `artifacts/model`; `train` also writes such a folder, and `export-onnx` makes an ONNX copy of it, which runs on the CPU only. A guidance model is refused.

### Web page

```bash
uv run streamlit run demo/app.py --server.address 127.0.0.1 --browser.gatherUsageStats false -- --data tests/fixtures/sec
```

It opens a page where you paste a text or give an accession number, and see the labels, every probability and the cleaned text. With `--data tests/fixtures/sec` the filings committed for tests, listed in `tests/fixtures/sec/accessions.txt`, work without a network. Leave `SEC_USER_AGENT` unset then, or a filing that is not there is downloaded into that folder. It uses the stub unless `--model` after the `--` names a model folder.

### Endpoints

| Endpoint | Body | Reply |
|---|---|---|
| `GET /health` | | `{"status": "ok"}` |
| `GET /model` | | model version, label keys, thresholds |
| `POST /classify` | `{"texts": [...]}` or `{"accessions": [...]}` | `model_version` and `results` |

Each result has `accession` (null for a pasted text), `probabilities` (one per label), `labels` (those at or above their threshold) and `text` (what the model was given).

### Options

| Command | Options (default) |
|---|---|
| `serve` | `--model` (required); `--host` (`127.0.0.1`); `--port` (`8080`); `--data` (`data`); `--device` (`cpu`); `--limit` lowers the most items per request |
| `bench` | `--model` (required: a model folder, `stub` or `tfidf`); `--corpus` (`data/corpus.parquet`); `--batch-size` (1 and 32); `--limit` (200 filings); `--seed`; `--device` (`cpu`); `--out` (`reports`) |

`bench` writes `bench-<model version>-<device>.json`. The `cost` command reads these files from its own `--out` folder.

Downloading a filing that is not saved needs `SEC_USER_AGENT`. The [README](../README.md) says how to set it.

### From Python

`filing_nlp.serve.classify.open_classifier(model, data=..., device=...)` returns a classifier with `classify_texts` and `classify_accessions`, without a server.

## Known limits

- There is no authentication and no rate limit. The server listens on this machine only, unless `--host` says otherwise. Do not expose it to the internet as it is.
- The model takes one request at a time.
- A long filing is read by its start and end only. There is no `--long-docs` here.
- A filing is found only if it is saved already, or belongs to a company in the universe or to the one named by the first ten digits of its number.
- One wait for SEC longer than 10 seconds fails the request with 503.
- Looking an unknown accession number up in SEC's company lists stops after about 15 seconds with 503. Asking again carries on where it stopped, and gives 404 once every list has been read. A request that waits 15 seconds behind another search also gets 503. Retries of a failing download can add to these times.
- While a download is writing to the same data folder, asking by accession number can fail.
- The benchmark times the model call only, not cleaning or HTTP.
- No trained model is committed to the repository. The published one is [downloaded separately](models.md#the-model-folder).
