# Practice run before the real training

**The settings in `configs/train.yaml` fit: 6.6 GB at most, and an estimated 1.7 hours at worst.** The
limits are 16 GB and 2 hours, so nothing was changed.

Apple M5, 32 GB, torch 2.16.0, 22 December 2026. ModernBERT-base on MPS, bfloat16, batch 8, 512 tokens.
Other work was running at the same time (load average 17 to 19), so a quiet machine should be faster.

| Corpus | Training filings | Steps | Seconds a step | Peak memory | Validation, per filing |
|---|---|---|---|---|---|
| The committed test filings | 22 | 3 | 0.81 | 5.7 GB | 70 ms |
| 1,000 copies, every one 512 tokens | 1,000 | 125 | 1.07 | 6.6 GB | 56 ms |

The time per validation filing includes saving the weights. The first run was set to 9 steps and stopped
early. The second covered one epoch. Scores are left out on purpose: the copies teach nothing.

## Estimate for the real run

The downloaded filing lists hold 12,128 training and 3,568 validation filings before near-copies are
dropped. With every filing at the full 512 tokens:

- 3 epochs of 1,516 steps at 1.07 s: 1.35 hours
- 6 checks of 3,568 validation filings at 56 ms: 0.33 hours
- **1.7 hours in total**

About 4 in 10 of the test filings are shorter than 512 tokens, so the real run should take less. This is
an estimate; the real run records its own time and memory in `training.json`.

## Run it again

```
uv run filing-nlp build-corpus --offline --fixtures tests/fixtures/sec --out /tmp/fx
uv run python benchmarks/practice_corpus.py --corpus /tmp/fx/corpus.parquet --out /tmp/copies.parquet
uv run filing-nlp train --config configs/train.yaml --corpus /tmp/copies.parquet --out /tmp/practice --device mps
```

That trains for up to 3 epochs; the table's second row used the same file with `epochs: 1`.
