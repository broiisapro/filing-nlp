# Which encoder to fine-tune

**Choice: `answerdotai/ModernBERT-base`, trained with bfloat16 autocast on MPS.**

The rule was set beforehand: ModernBERT unless it fails on this hardware, and only then
`microsoft/deberta-v3-small`. It did not fail. It also learned faster and ran faster on
MPS than DeBERTa, with the same memory; DeBERTa was faster on the CPU.

## Setup

Apple M5, 32 GB, macOS 27.3, torch 2.16.0, transformers 5.27.1, 22 December 2026. Made-up filings of
exactly 512 tokens (no padding), 12 labels, AdamW at 5e-5, batch 8, 100 steps, seed 13. Peak memory is
the largest `torch.mps.driver_allocated_memory()` seen after a backward pass. The script stops if the
model or the batch is not on MPS, or if PyTorch's CPU fallback is switched on.

| Model | Revision | Licence | Parameters |
|---|---|---|---|
| `answerdotai/ModernBERT-base` | `8949b909ec900327062f0ebf497f51aef5e6f0c8` | Apache-2.0 | 149.6 M |
| `microsoft/deberta-v3-small` | `a36c739020e01763fe789b4b85e2df55d6180012` | MIT | 141.9 M |

## Training for 100 steps on MPS

| Model | Precision | Seconds a step | Peak memory | NaN | Loss, first 10 steps | Loss, last 10 steps | Full run |
|---|---|---|---|---|---|---|---|
| ModernBERT | float32 | 1.69 | 8.7 GB | no | 0.474 | 0.055 | 1.85 h |
| ModernBERT | float16 | 0.91 | 6.6 GB | no | 0.479 | 0.065 | 1.03 h |
| **ModernBERT** | **bfloat16** | **0.94** | **6.5 GB** | **no** | **0.476** | **0.036** | **1.07 h** |
| DeBERTa | float32 | 1.70 | 8.6 GB | no | 0.622 | 0.360 | 1.98 h |

Always answering with each label's frequency would score 0.391, so ModernBERT learned the task and
DeBERTa had only just begun to. ModernBERT in float32 with batch 16 (15 steps) took 3.02 s a step and
14.0 GB, which is only about 10% faster per filing for 60% more memory.

"Full run" is an estimate, not a measurement: 10,000 training filings for 3 epochs, plus 3 passes over
2,000 validation filings, all at the full 512 tokens. Shorter filings make it faster.

## Classifying

| Model | MPS, batch 32, per filing | CPU, batch 1, median | CPU, batch 1, 95th percentile |
|---|---|---|---|
| ModernBERT | 53 ms | 133 ms | 145 ms |
| DeBERTa | 126 ms | 91 ms | 127 ms |

Neither reaches the 50 ms target on the CPU as it is. An int8 export is the next thing to try.

## Notes

- One seed and one learning rate each. This shows what works on the machine, not which model would
  score higher on real filings after tuning.
- Other work was running on the machine. The float32 runs had the higher load, so the gain from
  bfloat16 is somewhat less certain than the table suggests.
- ModernBERT gives the same answers on MPS and CPU: on four texts, with and without padding, the logits
  differed by at most 2e-5 and no parameter's gradient by more than 0.1%.
- bfloat16 over float16: equal speed, and it has float32's range, so it needs no loss scaling.
- DeBERTa's tokenizer does not load with the pinned dependencies; it needs `sentencepiece` as well. Its
  checkpoint is stored in float16 and loads that way unless float32 is asked for.

## Run it again

```
uv run python benchmarks/encoder_choice.py modernbert --precision bfloat16 --out result.json
uv run --with sentencepiece python benchmarks/encoder_choice.py deberta --out result.json
```
