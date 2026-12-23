# The real training runs

**Learning rate 1e-4 did best on validation: macro-F1 0.856, against 0.828 for the TF-IDF baseline.**
It is what `configs/train.yaml` now has. The test split was not looked at here.

ModernBERT-base on 12,123 training filings, checked on 2,922 validation filings. Apple M5, 32 GB, MPS,
torch 2.16.0, bfloat16, batch 8, 512 tokens, 3 epochs (4,548 steps), seed 13, 22 December 2026. The three
runs differ only in their learning rate.

| Learning rate | Validation macro-F1 | Validation loss | Time | Peak memory |
|---|---|---|---|---|
| 2e-5 | 0.8255 | 0.0852 | 64 min | 12.4 GB |
| 5e-5 | 0.8505 | 0.0795 | 64 min | 12.4 GB |
| **1e-4** | **0.8559** | 0.0828 | 60 min | 13.5 GB |

The rule was set before the runs: the highest macro-F1 wins, and if the best two are within 0.005, the one
with the lower validation loss. The lead is 0.0054, so 1e-4 only just wins outright; as a tie, 5e-5 would
have won. With one seed each, this does not show that 1e-4 is really the better of the two.

## How the winner learned

| Step | Training loss | Validation loss | Validation macro-F1 |
|---|---|---|---|
| 758 | 0.164 | 0.109 | 0.720 |
| 1,516 | 0.085 | 0.079 | 0.800 |
| 2,274 | 0.055 | 0.075 | 0.818 |
| 3,032 | 0.049 | 0.071 | 0.845 |
| 3,790 | 0.024 | 0.084 | 0.851 |
| 4,548 | 0.019 | 0.083 | 0.856 |

In the last epoch the validation loss goes up while macro-F1 still improves. That is what growing
overconfidence looks like, so do not read the probabilities as exact chances.

## What to keep in mind

- Macro-F1 here is a little flattering, for both models: thresholds were tuned on the same validation
  filings, and for the encoder the best step and learning rate were chosen on them too.
- Some labels have few validation filings: 14 for completed acquisitions (2.01, F1 0.71) and 25 for
  unregistered share sales (3.02, F1 0.67). On 3.02 the baseline does better, with 0.82.
- Every run was best at its last check, and the highest rate won. More epochs or a higher rate might gain
  a little. Neither was tried.

## Run it again

```
uv run filing-nlp train --config configs/train.yaml --corpus <corpus.parquet> --out <folder> --device mps
```

`training.json` in the model folder has the corpus hash, the settings, the time, the memory and every loss.
On MPS a second run can differ slightly; only the CPU was tested to give the same weights for the same seed.
