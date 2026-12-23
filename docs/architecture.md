# Architecture

filing-nlp reads the text of an SEC 8-K filing and says what it is about: earnings, a change of officers, a material agreement, an acquisition, new debt and so on. A filing can be about several things at once, so this is multi-label classification.

Three models answer the same question on the same test set:

1. **TF-IDF** with one logistic regression per label.
2. **The LLM baseline**: a large language model asked once per filing, with no training.
3. **A small encoder fine-tuned on a laptop.**

The scores are in the [model comparison](../reports/comparison.md). A second, smaller task reads press releases: does the company raise, lower or keep its forecast? Its scores are agreement with labels that a language model made, not a person. It has [its own page](guidance.md).

This page describes the design.

## How data moves

```mermaid
flowchart LR
    edgar[("SEC EDGAR")] --> sec["sec<br/>download and cache"]
    sec --> corpus["corpus<br/>clean, label, split"]
    corpus --> parquet[("corpus.parquet")]
    parquet --> tfidf["TF-IDF baseline"]
    parquet --> llm["LLM baseline"]
    parquet --> ft["fine-tuned encoder"]
    tfidf --> preds[("predictions files")]
    llm --> preds
    ft --> preds
    preds --> evaluation["eval and analysis"]
    parquet --> evaluation
    ft --> folder[("model folder")]
    folder --> serve["serve, demo, bench"]
    parquet --> search["index and retrieval"]
```

The models never talk to the evaluation directly. Each writes a predictions file of one shape, and the same code scores all of them.

## The parts

| Part | What it does |
|---|---|
| `filing_nlp/sec` | Client for SEC EDGAR: rate limit, retries, a write-once cache with a manifest, and an offline mode for tests |
| `filing_nlp/corpus` | HTML to plain text, leakage removal, labels from EDGAR's item list, splits, `corpus.parquet`, and the press releases for the guidance task |
| `filing_nlp/models` | The TF-IDF baseline, the LLM baseline's classifier, fine-tuning, prediction, ONNX export, long documents |
| `filing_nlp/llm` | One provider interface to the language model, with live, recorded and mock versions, and the language model's labels for the guidance task |
| `filing_nlp/eval` | Decision thresholds, metrics with confidence intervals, model comparison, scores for the guidance task and for search |
| `filing_nlp/analysis` | The most confident mistakes, which labels get confused, and labels compared with the headings in the documents |
| `filing_nlp/labeling` | For the guidance task: the list of test releases, their labels from a language model, and a tool for labelling them yourself |
| `filing_nlp/serve`, `demo` | An HTTP API (FastAPI) and a small web page (Streamlit) |
| `filing_nlp/index`, `filing_nlp/retrieval` | Search over the filings, answering with quotes that are checked against the source |
| `filing_nlp/bench.py`, `cost.py` | Latency and throughput, and cost per 1,000 documents |
| `filing_nlp/cli.py` | The `filing-nlp` command: every command is declared here and loads its part only when used |
| `filing_nlp/schemas.py`, `interfaces.py` | The file shapes and interfaces the parts share |

The shared file shapes are checked on every read and write, so a part that produces a wrong table fails there and not three steps later.

More on each part: [corpus and leakage](corpus.md), [models](models.md), [evaluation](evaluation.md), [serving and speed](serving.md), [search and questions](search.md), [guidance task](guidance.md).

## Labels

Nobody labels these filings by hand. When a company files an 8-K it states which items the filing reports, and EDGAR publishes that list. `configs/labels.yaml` keeps the eleven items used as labels and groups every other item as `other`.

- Item 9.01 only says that exhibits are attached, so it is not a label.
- Amendments (8-K/A) are dropped: they repeat an earlier filing.
- A filing left with no label is dropped.

The price of free labels is noise. Companies do not all choose items the same way.

## Leakage rules

The label is printed in the filing, as a heading such as "Item 2.02 Results of Operations and Financial Condition". A model that sees the heading only has to read it, and its score means nothing. So cleaning removes:

- the cover page, up to the first item heading;
- item headings, including ones split across HTML tags or written with unusual spaces;
- every standard item title, with or without its number, for all 8-K items and not only the labels (four that are also ordinary phrases go only when written as a title);
- item numbers and Regulation FD mentioned in running text;
- the exhibit index, Item 9.01 and the signature block;
- stock sentences that name items.

Nothing marks where text was removed, because a marker would be a clue too.

The whole cleaned corpus is scanned for item codes and titles, and building it fails on any hit. A second check is run by hand: `eval --models tfidf,tfidf-first-200` also scores the TF-IDF model on only the first 200 characters of each filing, and if that does nearly as well as on the full text, something may still be leaking. That check is in the [model comparison](../reports/comparison.md), and [the error analysis](../reports/errors.md) discusses it.

## Splits

| Split | Filings accepted | Companies |
|---|---|---|
| train | 2019 to 2022 | about 80% of companies |
| validation | 2023 | all |
| test | 2024 to 2025 | all |

Dates are in US Eastern time, as EDGAR works. About a fifth of the companies never appear in train. Whether a company is held out depends only on its identifier and a fixed seed, so adding a company moves no other. Every test score is reported twice: over all companies, and over the unseen ones alone.

Companies reuse the same sentences and change only dates and amounts, so a repeated text is kept only in the earliest split that has it. It is removed from validation and test if train has it, and from test if validation has it. Copies are compared by their letters alone: texts that differ only in numbers, capitals, spacing or punctuation count as copies.

The companies are chosen from today's largest, so companies that have since disappeared are missing.

## Models

**TF-IDF** uses words and word pairs, with class weights for rare labels. Its vocabulary is learned from train only.

**The LLM baseline** gets one prompt per filing and must answer in JSON. An answer that cannot be read counts as predicting no label and stays in the results, because dropping it would flatter the score. Replies are recorded with a hash of the prompt, so that a comparison can be run again from the recordings without a key, and a recording made with another prompt is refused. Its recorded answers for the whole test split are committed.

**The fine-tuned encoder** is ModernBERT-base. It reads 512 tokens: the start of the filing and its end. `predict --long-docs chunk` reads a long filing in windows instead. The choice against DeBERTa-v3-small is settled, on [measurements on Apple's GPU](../benchmarks/encoder-choice.md). Using DeBERTa instead would also need `sentencepiece` added to the dependencies.

## Scoring

- Decision thresholds are chosen on validation only; the code refuses other rows.
- Micro and macro F1, per-label precision and recall, subset accuracy and calibration error. The LLM baseline gives yes or no answers, so calibration does not apply to it.
- 95% intervals come from resampling filings. One model is said to beat another only if the interval of the difference excludes zero.
- Every scoring of the real test split is logged, and reports say how many there have been. Practice runs on the committed filings are not logged.

## Choices and reasons

| Choice | Reason |
|---|---|
| Only SEC's documented endpoints, at most 5 requests a second, with a declared contact | SEC's fair-access rules |
| Raw files written once and never changed | A run can stop and resume, and results can be traced to their source |
| Split by time and by company | A model used in practice reads later filings, often from companies it has not seen |
| Parquet files between the parts | Each part can be run and tested alone |
| Small encoder | It has to train on a laptop and answer quickly on a CPU |
| CPU build of torch on Linux | CI has no GPU, and the default build downloads gigabytes of unused libraries |
| Weights loaded from safetensors or ONNX files only | Loading a pickle can run code |
| Tests use fixtures, a tiny model and recorded replies | They run with no network and no key |
