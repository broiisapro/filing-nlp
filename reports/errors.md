# What the models get wrong

All numbers are for the test split: 5,782 filings from 2024 and 2025. The scores are in [comparison.md](comparison.md).

**In short:**

- Most of the 50 mistakes read for each model aren't about understanding the text. The same news can go under more than one item, and the company picked another one than the model did.
- The fine-tuned model misses 76% of the labels whose section lies in the part of a long filing that it skips. It misses 9% of the labels it can read.
- Its most confident mistakes include 7 where the entry on EDGAR is wrong. Such entries are rare: 23 of 5,782 filings.
- No sign that the text gives labels away.

## Most mistakes are about two items

Regulation FD disclosure (7.01) and other events (8.01) make up about 60% of all wrong labels.

| | Fine-tuned | TF-IDF | LLM baseline |
| --- | --- | --- | --- |
| Wrong labels | 1,817 | 2,655 | 2,033 |
| of these, 7.01 or 8.01 | 62% | 64% | 61% |

The rules let a company report almost anything under either one. PNC announced the slides for its earnings calls under 8.01 through most of 2023, then moved the same sentence to 7.01. The fine-tuned model learned the old habit: 7 of the 8 such filings in the test split are among its 50 most confident mistakes.

## Fifty mistakes of each model, sorted

For the fine-tuned model and TF-IDF these are the 50 most confident mistakes. The LLM baseline only answers yes or no, so its 50 are a fixed random pick. **The columns can't be compared with each other for that reason**, and the first two say nothing about an average mistake.

| Kind | Fine-tuned | TF-IDF | LLM baseline |
| --- | --- | --- | --- |
| Label noise: wrong on EDGAR | 7 | 11 | 0 |
| Label noise: the company's choice | 26 | 34 | 33 |
| Only a reference | 3 | 0 | 6 |
| Not read | 9 | 0 | 0 |
| Two items in one filing | 2 | 0 | 10 |
| Too short | 0 | 0 | 0 |
| Leakage cue | 0 | 0 | 0 |
| Real mistake | 3 | 5 | 1 |

- **Wrong on EDGAR:** the headings in the filing show another item than the list on EDGAR, which is where our labels come from. The model was right.
- **The company's choice:** the text fits the model's answer as well, and other companies file the same news that way.
- **Only a reference:** the item's section says no more than "see Item 1.01". The words that name the item are taken out of the text, so nothing is left to find.
- **Not read:** the section is in the middle of a long filing. The fine-tuned model reads the first 382 and the last 128 tokens.
- **Two items in one filing:** the model found one item and missed another that is in the text.
- **Real mistake:** the text makes the right answer clear.

The mistakes were sorted once, without a second check, and the line between "the company's choice" and "real mistake" is a judgement. Every one is listed in [error-kinds.csv](error-kinds.csv).

## Checked on every filing

These counts come from the headings printed in all 5,782 filings, not from reading. They are in [label-checks.json](label-checks.json).

| Where the evidence for a label is | Labels | Missed by fine-tuned | Missed by TF-IDF | Missed by LLM baseline |
| --- | --- | --- | --- | --- |
| No such heading in the filing | 14 | 13 | 12 | 13 |
| Only a reference | 546 | 107 (20%) | 102 (19%) | 98 (18%) |
| In the part the fine-tuned model skips | 90 | 68 (76%) | | |
| Everything else | 7,390 | 642 (9%) | | |
| Everything else, for models that read more | 7,480 | | 849 (11%) | 836 (11%) |

- 2,406 filings are too long for the fine-tuned model to read whole. That costs it few labels, because a skipped section is rare: 68 of its 830 missed labels. Reading long filings in pieces could win back at most those.
- The limit of "only a reference" is a section under 300 characters that names another item. Longer ones count as text, so the real number is a little higher.

## Does the text give labels away?

None of the 150 mistakes comes from a leftover item number or title. TF-IDF on only the first 200 characters scores 0.662 macro F1, against 0.799 on the full text. It does better than the full text on one label, earnings results (0.949 against 0.916). That is what those filings say in their first sentence, not a leftover: "issued a press release announcing its financial results".

## Five examples

1. **Wrong on EDGAR.** [Marvell, September 2024](https://www.sec.gov/Archives/edgar/data/1835632/000183563224000151/): "notified the Company of his decision to resign from the Board". The filing's heading is 5.02, a director leaving. EDGAR lists 5.01, a change in control. The fine-tuned model and TF-IDF both said 5.02.
2. **The company's choice.** [Cheniere, June 2025](https://www.sec.gov/Archives/edgar/data/3570/000000357025000086/): "declared a quarterly cash dividend of $0.500 per share". Filed under 7.01, the fine-tuned model said 8.01.
3. **Only a reference.** [Sandisk, February 2025](https://www.sec.gov/Archives/edgar/data/2023554/000119312525027285/): Item 3.03 says only "The information set forth under Item 5.03 below is incorporated into this Item 3.03 by reference."
4. **Not read.** [Salesforce, June 2024](https://www.sec.gov/Archives/edgar/data/1108524/000110852424000014/): the vote results fill the start. The new stock plan for its officers (5.02) comes after the point where the fine-tuned model stops reading.
5. **Real mistake.** [FedEx, January 2025](https://www.sec.gov/Archives/edgar/data/1048911/000119312525017263/): "approved a change in the Company's fiscal year end from May 31 to December 31". That is 5.03. The fine-tuned model said 8.01.

## Run it again

```
uv run filing-nlp errors --models tfidf,ft,llm --corpus … --preds … --out …
uv run python -m filing_nlp.analysis.sections --models tfidf,ft,llm --corpus … --preds … --model-folder …
```

The first lists each model's 50 mistakes and which labels it confuses, the second makes `label-checks.json`. Both refuse a model whose test score isn't on record.
