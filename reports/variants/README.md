# Two other versions of the fine-tuned model

**Neither replaces the main model.** The int8 copy scores the same and its file is a quarter of the size. Reading long filings whole finds most of the labels the main model skips, but adds more wrong ones, so overall it is no better.

Both decisions were made on [validation](comparison-validation.md). The [test split](comparison.md) was scored once afterwards, and it agrees.

| Version | Macro F1 | Against the main model | Micro F1 | Against the main model |
| --- | --- | --- | --- | --- |
| `ft`, the main model | 0.837 | | 0.888 | |
| `ft-onnx`, int8 | 0.837 | +0.001 (-0.002 to +0.004) | 0.887 | -0.001 (-0.002 to 0.000) |
| `ft-chunk`, long filings read whole | 0.838 | +0.002 (-0.010 to +0.015) | 0.881 | -0.007 (-0.011 to -0.003) |

All 5,782 test filings. Ranges in brackets are 95% intervals of the difference.

## The int8 copy

- It may lose less than 1.0 point of macro F1. It loses 0.17 points on validation and none on the test split (+0.08), so it passes. `eval` checks this and fails otherwise.
- It isn't the same model in every answer: 116 of the 5,782 test filings get a different set of labels.
- **Use it for its size, not its speed.** The file is 153 MB against 598 MB. On the Mac it was measured on, one filing takes a median of 68 ms against 75 ms, but batches of 32, which it gets in groups of 8 to save memory, are slower (6.8 against 9.1 filings a second), and so are [filings that fill the model's 512 tokens](../../benchmarks/onnx.md). A server for it peaks at up to 2.1 GB, against 1.8 GB.
- Neither its scores nor its speed were measured on an x86 processor.

## Long filings read whole

2,406 test filings are too long for the main model, which reads their start and end. The other 3,376 get the same probabilities from both versions, and differ only because each version has its own thresholds.

| On the 2,406 long filings | Main model | Read whole |
| --- | --- | --- |
| Labels missed | 497 | 393 |
| Wrong labels added | 552 | 811 |
| Micro F1 | 0.867 | 0.854 |
| Macro F1 | 0.826 | 0.826 |

- It does what it is meant to: of the 90 labels whose section the main model skips, it misses 18 instead of 68.
- The price is 259 more wrong labels on the long filings. Half of them (130) are "Other events". A likely reason is that each label gets its highest probability from any window, so every extra window is one more chance to be wrong. That wasn't tested.
- For companies with no filing in the training data its macro F1 is higher by 0.023, but the interval (-0.009 to +0.059) includes zero, so that is no clear difference.

## Where the numbers come from

- The scores and differences: `filing-nlp eval --models ft,ft-onnx,ft-chunk --out reports/variants`, with `--corpus` and `--preds` for the real files.
- The labels in the skipped part: `python -m filing_nlp.analysis.sections --models ft-chunk --cut-model ft-chunk --out reports/variants`, with the same options and `--model-folder`. In `label-checks.json`, "not read" means the part that the main model skips.
- The table of long filings, the wrong "Other events" labels and the 116 filings: `python -m filing_nlp.analysis.versions --models ft,ft-onnx,ft-chunk --out reports/variants`, with the same options. It writes `long-filings.json`, and a test compares this page with that file. It reads the finished predictions and records no test run.
- The main model's line appears twice in the [record of test runs](../test-evaluations.jsonl). The second run scored the same predictions again for this comparison, gave the same scores, and nothing was chosen from it.
