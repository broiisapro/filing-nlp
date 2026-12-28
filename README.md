# filing-nlp

filing-nlp classifies what an SEC 8-K filing is about (earnings, executive changes, material agreements, acquisitions, financings) from the text alone. Labels come from EDGAR's own item metadata, item headings are stripped so that they don't give the answer away, and the test set holds out both later years and companies never seen in training. A small encoder fine-tuned on a laptop is compared with a prompt-only LLM and a TF-IDF baseline on accuracy, calibration, speed and cost.

<!-- from-reports:result edb05c9cf759 d2c2272f8773 -->
**The fine-tuned encoder beats the TF-IDF baseline. It and the prompt-only LLM baseline split the result.**

On 5,782 test filings the encoder's macro F1 is 0.837 against 0.799 for TF-IDF, ahead by 0.038 (0.021 to 0.053); on micro F1 it is ahead by 0.046 (0.040 to 0.052). The LLM is ahead of the encoder on macro F1 by 0.017 (0.001 to 0.034). The encoder is ahead of the LLM on micro F1 by 0.014 (0.007 to 0.020).

**The LLM may have seen the test filings in training**, so its score may be flattered.
<!-- /from-reports -->

![The web demo's answer for one filing: two labels, and the probability of every label](docs/demo.png)

The web demo running the [published fine-tuned model](https://huggingface.co/broiisapro/filing-nlp-8k-topics) on one test filing about a new credit agreement. Both labels it gives are the ones the company filed. One picked filing says nothing about accuracy.

## Results

<!-- from-reports:comparison 60dbe8fc8978 1cdb9ac2999a -->
Test split, 5,782 filings. Brackets are 95% intervals.

| Model | Macro F1 | Micro F1 | All labels right | Calibration error |
| --- | --- | --- | --- | --- |
| TF-IDF baseline | 0.799 (0.782 to 0.813) | 0.842 (0.836 to 0.848) | 0.654 (0.642 to 0.667) | 0.061 |
| Fine-tuned ModernBERT | 0.837 (0.820 to 0.852) | 0.888 (0.882 to 0.894) | 0.785 (0.774 to 0.796) | 0.016 |
| Prompt-only LLM | 0.854 (0.841 to 0.865) | 0.875 (0.868 to 0.881) | 0.765 (0.754 to 0.775) | not applicable |
| TF-IDF on the first 200 characters (leak check) | 0.662 (0.642 to 0.680) | 0.778 (0.770 to 0.785) | 0.588 (0.575 to 0.601) | 0.080 |

The prompt-only LLM is claude-sonnet-5-6. It only answers yes or no, so it has no calibration error.
<!-- /from-reports -->

Macro F1 is the plain average over labels, so rare labels count as much as common ones. Micro F1 counts every label of every filing once. The full [comparison](reports/comparison.md) has the differences between every pair of models, each with its interval.

### Companies never seen in training

<!-- from-reports:unseen edb05c9cf759 1fba746f846d -->
1,226 of the test filings are from companies with no filing in the training data.

| Model | Macro F1 | Micro F1 | All labels right | Calibration error |
| --- | --- | --- | --- | --- |
| TF-IDF baseline | 0.740 (0.694 to 0.776) | 0.820 (0.808 to 0.833) | 0.588 (0.561 to 0.615) | 0.064 |
| Fine-tuned ModernBERT | 0.803 (0.762 to 0.838) | 0.861 (0.849 to 0.876) | 0.727 (0.705 to 0.752) | 0.023 |
| Prompt-only LLM | 0.840 (0.804 to 0.868) | 0.880 (0.867 to 0.894) | 0.772 (0.749 to 0.795) | not applicable |
| TF-IDF on the first 200 characters (leak check) | 0.604 (0.551 to 0.652) | 0.756 (0.739 to 0.771) | 0.536 (0.509 to 0.563) | 0.077 |

Here the encoder is still ahead of TF-IDF, by 0.062 (0.016 to 0.108) on macro F1. The LLM is ahead of the encoder on micro F1 by 0.018 (0.005 to 0.031). On macro F1 the difference, LLM minus encoder, is 0.037 (-0.003 to 0.078): no clear difference.
<!-- /from-reports -->

### Speed, memory and cost

<!-- from-reports:speed 618cb7bdf436 0eeddbb30808 -->
| Model | Median time for one filing | Filings a second, batches of 32 | API cost per 1,000 |
| --- | --- | --- | --- |
| TF-IDF baseline, CPU | 0.6 ms | 5,172 | no API fee |
| Fine-tuned ModernBERT, CPU | 75 ms | 9 | no API fee |
| Fine-tuned ModernBERT, MPS | 29 ms | 21 | no API fee |
| Prompt-only LLM | not compared | not compared | $3.60 |

Measured on Apple M5 with 10 cores and 32 GB, on 2026-12-23, on 200 test filings as they are (median 1,391 characters), with a load average of at most 4.9 when each run began.

The target of a median of at most 50 ms on the CPU, for a filing of 512 tokens, is **not met**: the fine-tuned model takes 135 ms on filings that long ([measured separately](benchmarks/onnx.md)).

Peak memory of the fine-tuned model on CPU: 1.76 GB (serving process, peak resident memory, after answering the sample filings over HTTP in requests of up to 32).

The LLM's cost ($20.84 for the whole test split) is what the same tokens would cost at API prices, not money paid. It leaves out the tokens its command-line client adds. No speed is claimed for it.
<!-- /from-reports -->

### How the LLM baseline was run

<!-- from-reports:llm-run e4600847cf8a fdc8b9c8dda0 -->
- Model: claude-sonnet-5-6, version `llm-a2f85104499a` here. It got the list of labels and the filing, and no examples. Filings over 3,000 pieces (words and punctuation marks) were cut in the middle.
- It ran through a command-line client on a subscription, on 2026-12-22. Every filing of the test split was asked about once. One answer couldn't be read and counts as an abstention.
- The client doesn't let you set the temperature, so another run may give other answers. The model's reasoning can't be switched off, so it was set to the lowest effort.
- The client adds about 630 tokens of its own to each request: account and machine details and the date, nothing about the labels.
- Cost: $3.60 per 1,000 filings, $20.84 for the split. That is what the same tokens would cost at API prices, counting our prompt and the reply but not the client's own tokens. It isn't money paid. Price from [the model's page](https://platform.claude.com/docs/en/models/sonnet-5-6/overview), 2026-12-22.
- Its speed wasn't measured in a way that can be compared, so this page says nothing about it.
- **Its score may be flattered.** Its maker gives October 2026 as the training cutoff, after every filing in the test split. It may have seen these filings with their item numbers. The other models learned only from filings up to 2022, with thresholds from 2023.
<!-- /from-reports -->

### Two other versions of the encoder

<!-- from-reports:variants bdf6b8f664c2 487b4a854c55 -->
**Neither replaces the main model.** Each was judged on the validation filings first, and the test split was scored afterwards. Test split, 5,782 filings, 95% intervals:

| Version | Macro F1 | Micro F1 |
| --- | --- | --- |
| Main model | 0.837 (0.820 to 0.852) | 0.888 (0.882 to 0.894) |
| Int8 copy | 0.837 (0.820 to 0.853) | 0.887 (0.881 to 0.893) |
| Long filings read whole | 0.838 (0.823 to 0.853) | 0.881 (0.876 to 0.887) |

**The int8 copy is smaller, and overall no faster.** Storing the weights as 8-bit numbers takes the model file from 598 MB to 153 MB. Its scores show no clear difference, though 116 of the 5,782 test filings get a different set of labels. On filings as they are, the median for one filing is 68 ms against 75 ms, and in batches of 32 (the model gets them 8 at a time) it does 6.8 filings a second against 9.1. Its server peaked at 2.14 GB in that run, against 1.76 GB. On filings that fill the model it takes 154 ms against 135 ms ([measured separately](benchmarks/onnx.md)).

**Reading long filings whole finds more and adds more.** `predict --long-docs chunk` reads a long filing in windows of 512 tokens that overlap by 128, and each label gets its highest probability from any window. The main model reads only the start and the end. Macro F1 shows no clear difference, and micro F1 is lower by 0.007 (0.003 to 0.011). On the 2,406 long test filings:

|  | Main model | Read whole |
| --- | --- | --- |
| Labels missed | 497 | 393 |
| Wrong labels added | 552 | 811 |
| Micro F1 | 0.867 | 0.854 |

Of the 90 labels whose section the main model skips, it misses 18 instead of 68. The price is 259 more wrong labels.

Limits of both: neither was measured on an x86 processor, where int8 answers can come out a little differently. How much longer reading a filing whole takes was not measured. `serve` reads only the start and end of a long filing, and it gives an ONNX copy its filings in [smaller groups](docs/serving.md).
<!-- /from-reports -->

## What the models get wrong

<!-- from-reports:errors 4d91decef676 41fa44056801 -->
- 62% of the encoder's wrong labels are Regulation FD disclosure or other events, two items a company can use for almost any news.
- 2,406 of the 5,782 test filings are too long for the encoder to read whole. It misses 68 of the 90 labels (76%) whose section is in the part it skips, against 9% of the labels it can read.
- In 23 test filings the headings in the document disagree with the items EDGAR lists, which is where the labels come from.

[The error report](reports/errors.md) sorts 150 mistakes by cause. Five of them:

1. **Wrong on EDGAR.** [Marvell, September 2024](https://www.sec.gov/Archives/edgar/data/1835632/000183563224000151/): "notified the Company of his decision to resign from the Board". The filing's heading is 5.02, a director leaving. EDGAR lists 5.01, a change in control. The fine-tuned model and TF-IDF both said 5.02.
2. **The company's choice.** [Cheniere, June 2025](https://www.sec.gov/Archives/edgar/data/3570/000000357025000086/): "declared a quarterly cash dividend of $0.500 per share". Filed under 7.01, the fine-tuned model said 8.01.
3. **Only a reference.** [Sandisk, February 2025](https://www.sec.gov/Archives/edgar/data/2023554/000119312525027285/): Item 3.03 says only "The information set forth under Item 5.03 below is incorporated into this Item 3.03 by reference."
4. **Not read.** [Salesforce, June 2024](https://www.sec.gov/Archives/edgar/data/1108524/000110852424000014/): the vote results fill the start. The new stock plan for its officers (5.02) comes after the point where the fine-tuned model stops reading.
5. **Real mistake.** [FedEx, January 2025](https://www.sec.gov/Archives/edgar/data/1048911/000119312525017263/): "approved a change in the Company's fiscal year end from May 31 to December 31". That is 5.03. The fine-tuned model said 8.01.
<!-- /from-reports -->

## Limits

- The labels are the items each company chose to file under. The same news can fairly go under more than one item, and a few entries on EDGAR are simply wrong.
- Body text still hints at labels. Stripping headings and item numbers does not remove every clue.
- The companies are large ones listed when the data was collected, so many that shrank, merged or closed are missing.
- Only the main document of a filing is read, not its exhibits.
- The LLM baseline was asked once per filing, with no examples and no tuning of its prompt on the test split. Another prompt or run may score differently.
- The encoder's settings were compared on one run each, so small differences between them mean little.
<!-- from-reports:retraining c247187749fb 0360528877eb -->
- Retraining does not reproduce the published model exactly: a repeat of the same training on the same Mac gave 0.849 macro-F1 on validation, and the published model has 0.856.
<!-- /from-reports -->

## Model card

The weights are [on Hugging Face](https://huggingface.co/broiisapro/filing-nlp-8k-topics) under the `Apache-2.0` licence; [Try it](#try-it) downloads them.

**Intended use:** tagging the topic of 8-K filings from large US companies, for search, filtering and research on how such classifiers behave.

**Not for:** trading or investment decisions, legal or compliance review, filings other than 8-K, or other languages. The model says what a filing is about, not whether the news is good or what it is worth. Its probabilities are not exact chances.

### Data and labels

<!-- from-reports:data 7e33da9d7c29 f6adda9b07c6 -->
- **Data:** 20,827 8-K filings of 300 large US companies from SEC EDGAR, main document only.
- **Labels (12, a filing can have several):** material agreement (1.01), agreement terminated (1.02), acquisition or disposal (2.01), earnings results (2.02), new debt or obligation (2.03), unregistered share sale (3.02), director or officer change (5.02), charter or bylaw change (5.03), shareholder vote (5.07), regulation FD disclosure (7.01), other events (8.01), any other item.
- **Companies held out of training:** 20%, chosen by a hash of their SEC number.

| Split | Years | Filings |
| --- | --- | --- |
| train | 2019 to 2022 | 12,123 |
| validation | 2023 | 2,922 |
| test | 2024 to 2025 | 5,782 |
<!-- /from-reports -->

### Model

<!-- from-reports:model 35c995580687 5091039778b7 -->
- **Base model:** `answerdotai/ModernBERT-base` (Apache-2.0), revision `8949b909`, fine-tuned with one output per label.
- **Input:** the first 382 and the last 128 tokens of the cleaned text.
- **Training:** learning rate 0.0001, batch 8, up to 3 epochs, bfloat16, seed 13, on an Apple-silicon GPU. Time and memory are in [the run notes](benchmarks/real-run.md).
- **Thresholds:** one per label, chosen on validation.
- **Version:** `ft-1f059078fd2e`, corpus `9a89eb9dbfd0`.
<!-- /from-reports -->

### Scores by label

<!-- from-reports:per-label edb05c9cf759 82f8e37d6353 -->
| Label | Test filings | F1 TF-IDF | F1 fine-tuned | F1 LLM |
| --- | --- | --- | --- | --- |
| Material agreement | 695 | 0.847 | 0.872 | 0.833 |
| Agreement terminated | 84 | 0.538 | 0.769 | 0.768 |
| Acquisition or disposal | 47 | 0.629 | 0.591 | 0.662 |
| Earnings results | 1223 | 0.916 | 0.970 | 0.962 |
| New debt or obligation | 476 | 0.858 | 0.854 | 0.790 |
| Unregistered share sale | 80 | 0.750 | 0.740 | 0.925 |
| Director or officer change | 1393 | 0.957 | 0.971 | 0.982 |
| Charter or bylaw change | 227 | 0.914 | 0.941 | 0.968 |
| Shareholder vote | 594 | 0.995 | 0.995 | 0.991 |
| Regulation FD disclosure | 1412 | 0.712 | 0.807 | 0.759 |
| Other events | 1684 | 0.787 | 0.836 | 0.816 |
| Other item | 125 | 0.679 | 0.692 | 0.791 |

The intervals for macro and micro F1 are in [Results](#results). Single labels have none.
<!-- /from-reports -->

### Keeping the answer out of the input

- Item headings, item titles and item numbers are cut before any model reads a filing, and so are the cover page and exhibit lists where the code recognises them. A scan refuses to write a corpus in which it still finds a heading or an item number.
- Training, validation and test are separate periods of time, and some companies are in no training filing.
- A text that appeared in an earlier split is dropped from the later one.
- The baseline is also run on only the start of each filing, to catch a heading that was left behind.
- Thresholds and settings are chosen on validation. Each test scoring is logged in [a record](reports/test-evaluations.jsonl). Repeat runs of already scored versions in a separate copy of the repository, made to see that the figures come out the same, are not listed there.

## Search with checked quotes

`ask` finds the filings that answer a question and shows their own words. A language model can write the answer from them. It is shown only if every quote in it is word for word in the passage it names. The repository holds saved answers to the set questions, so with the real corpus and its index those replay without a key. [Search and questions](docs/search.md) has the commands.

<!-- from-reports:search 83777dc7fdd1 35cf2a94b9cb -->
The score is for finding the filing: 50 questions, written from filings before any search was run, over 20,827 filings. The expected filings are from 2019 to 2023. Recall@5 is the share of the expected filings among the first five found. Brackets are 95% intervals.

| Questions | Number | Recall@5 |
| --- | --- | --- |
| All questions | 50 | 0.890 (0.810 to 0.960) |
| Company named in the question | 25 | 1.000 (1.000 to 1.000) |
| Company not named | 25 | 0.780 (0.620 to 0.920) |

Where the company is named nothing was missed, but with so few questions up to 14% of such questions could still go wrong, which the interval cannot show. The passages are compared with `BAAI/bge-small-en-v1.5`, which runs on this computer.
<!-- /from-reports -->

Limits:

- The quote check shows that the words are in the filing, not that the answer follows from them.
- No score says whether the answers are right.
- Every set question has an answer in the filings. What happens when there is none is not measured.

## Guidance in press releases

<!-- from-reports:guidance 7c74d551bec6 129dc706f36f -->
Does a press release raise, lower or keep the company's own forecast? **The labels that answers are scored by were made by a language model, not a person.** A score is agreement with a language model's labels. It does not show how often a person would agree.

Two language models each labelled all 300 test releases, neither seeing the other's answer. They gave the same label for 286 of them (95.3%); Cohen's kappa between them is 0.939 (0.906 to 0.969). The first of the two read the other 14 again and settled them, judging its own answers. Both have the same maker, so their agreement does not show that the labels are right. No person has checked them.

| Model | Same label as a language model | Kappa | Macro F1 |
| --- | --- | --- | --- |
| most-common, one fixed answer | 0.300 (0.247 to 0.353) | 0.000 (0.000 to 0.000) | 0.092 (0.079 to 0.104) |
| keyword rule | 0.633 (0.577 to 0.687) | 0.508 (0.431 to 0.578) | 0.523 (0.478 to 0.566) |
| fine-tuned ModernBERT | 0.737 (0.683 to 0.783) | 0.654 (0.584 to 0.714) | 0.656 (0.588 to 0.714) |

Brackets are 95% intervals. Only 13 releases are labelled as lowering a forecast, so that label's score is rough.

The fine-tuned model learned from 2,266 releases from before 2024, and its settings were chosen on 734 more. **Those labels were made by another language model, [internlm/Intern-Decision-4B](https://huggingface.co/internlm/Intern-Decision-4B), run on one Mac (8-bit (Q8_0)). No person has checked them.** That model is a public fine-tune of Qwen/Qwen3.5-4B. In a trial it gave the same label as a larger language model's reading for 20 of 20 releases, and for 6 of 10 harder ones. It was picked by that trial, so expect it to do worse on the rest.

[How the task works](docs/guidance.md) and [the full comparison](reports/comparison-guidance.md).
<!-- /from-reports -->

The trained model, `ft-2a74b9259a13`, is [on Hugging Face](https://huggingface.co/broiisapro/filing-nlp-guidance) under the `Apache-2.0` licence.

## Install and check

This is the short version. [Running the project](docs/running.md) has every step, download and setting.

You need git, [uv](https://docs.astral.sh/uv/) and an Apple-silicon Mac or Linux; the lock file covers no other system. uv fetches Python 3.12 if it is missing.

```bash
git clone https://github.com/broiisapro/filing-nlp.git
cd filing-nlp
uv sync --frozen
uv run ruff check . && uv run ruff format --check .
uv run mypy filing_nlp
uv run pytest -q
```

On an Apple-silicon Mac, uv can pick a Python built for Intel Macs, and `uv sync` then stops, saying that the platform is not compatible with the lock file. Ask for the Apple-silicon Python in place of the plain `uv sync` line:

```bash
uv sync --frozen --python cpython-3.12-macos-aarch64-none
```

The tests use files committed to the repository. They need no network, no key and no model download.

`./scripts/check_offline.sh` runs those checks, then builds a corpus from the committed filings and scores the baselines on it. The committed replies used there for the LLM baseline are made up, so its scores there mean nothing.

The figures on this page are written from files in the repository by `scripts/readme_numbers.py`, and the same script fails if one has been edited by hand:

```bash
uv run python scripts/readme_numbers.py --check
```

## Try it

The web page:

```bash
uv run streamlit run demo/app.py --server.address 127.0.0.1 --browser.gatherUsageStats false -- --data tests/fixtures/sec
```

The HTTP API:

```bash
uv run filing-nlp serve --model stub &
sleep 10
curl -fsS -X POST localhost:8080/classify -H 'content-type: application/json' -d @tests/fixtures/classify_request.json
pkill -f '[f]iling-nlp serve'
```

No trained model is in the repository, so both commands above use a stub: its answers are fixed and are not predictions.

The trained model, `ft-1f059078fd2e`, is [published on Hugging Face](https://huggingface.co/broiisapro/filing-nlp-8k-topics). This downloads it into `artifacts/model`:

```bash
# The weights, model.safetensors, are 598 MB.
uv run hf download broiisapro/filing-nlp-8k-topics --local-dir artifacts/model
```

Running that line again after a broken download starts the weights from the beginning. On a slow or unsteady connection, fetch the weights with this line after it. Run it again after a stop, and it goes on from where it was:

```bash
curl -fL -C - -o artifacts/model/model.safetensors https://huggingface.co/broiisapro/filing-nlp-8k-topics/resolve/main/model.safetensors
```

Then give the API `--model artifacts/model` in place of `stub`, and add the same option to the end of the web page's command. The first start of this model can take longer than the pause in those lines, so wait until the server says it is running before you send a request. A model folder that you trained works the same way. Try the accession number `0000004977-20-000088` on the page, one of the filings committed for tests. Leave `SEC_USER_AGENT` unset for this, or a filing that is not among them is downloaded from SEC into `tests/fixtures/sec`. [More about the demo and the API](docs/serving.md).

## Settings

The tests need none. Downloading from SEC needs `SEC_USER_AGENT`, your name and an email address. Live calls to the LLM baseline need the `LLM_*` settings.

Set them in your shell, or copy the example file, fill it in and hand it to `uv run`:

```bash
cp .env.example .env
uv run --env-file .env filing-nlp fetch --universe configs/universe.csv --out ./data
```

A `.env` file is not read without `--env-file`. A variable already set in your shell wins over the file.

## More

- [Running the project](docs/running.md), from an empty folder to a trained model: what to download, what to set up, times and sizes
- [How it fits together](docs/architecture.md)
- [Building the corpus](docs/corpus.md), [the models](docs/models.md), [evaluation](docs/evaluation.md), [serving](docs/serving.md)
- [Search and questions](docs/search.md), and [a second task on guidance in press releases](docs/guidance.md)
- Licence: [MIT](LICENSE) for the code, `Apache-2.0` for the published weights
