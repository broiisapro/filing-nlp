# Model comparison on the test split

## All companies

| Model | Version | Macro F1 | Micro F1 | All labels right | Calibration error | Abstained |
| --- | --- | --- | --- | --- | --- | --- |
| ft | `ft-1f059078fd2e` | 0.837 (0.820 to 0.852) | 0.888 (0.882 to 0.894) | 0.785 (0.774 to 0.796) | 0.016 | 0 of 5782 |
| ft-onnx | `ft-onnx-b9461499c273` | 0.837 (0.820 to 0.853) | 0.887 (0.881 to 0.893) | 0.785 (0.774 to 0.795) | 0.016 | 0 of 5782 |
| ft-chunk | `ft-1f059078fd2e-chunk` | 0.838 (0.823 to 0.853) | 0.881 (0.876 to 0.887) | 0.758 (0.748 to 0.770) | 0.021 | 0 of 5782 |

| Difference | Macro F1 | Reading | Micro F1 | Reading |
| --- | --- | --- | --- | --- |
| ft-onnx minus ft | +0.001 (-0.002 to +0.004) | no clear difference | -0.001 (-0.002 to 0.000) | no clear difference |
| ft-chunk minus ft | +0.002 (-0.010 to +0.015) | no clear difference | -0.007 (-0.011 to -0.003) | ft scores higher |
| ft-chunk minus ft-onnx | +0.001 (-0.012 to +0.014) | no clear difference | -0.006 (-0.010 to -0.002) | ft-onnx scores higher |

| Label | Filings | F1 ft | F1 ft-onnx | F1 ft-chunk |
| --- | --- | --- | --- | --- |
| Material agreement (`item_1_01`) | 695 | 0.872 | 0.867 | 0.876 |
| Agreement terminated (`item_1_02`) | 84 | 0.769 | 0.787 | 0.737 |
| Acquisition or disposal (`item_2_01`) | 47 | 0.591 | 0.598 | 0.674 |
| Earnings results (`item_2_02`) | 1223 | 0.970 | 0.971 | 0.969 |
| New debt or obligation (`item_2_03`) | 476 | 0.854 | 0.850 | 0.823 |
| Unregistered share sale (`item_3_02`) | 80 | 0.740 | 0.726 | 0.797 |
| Director or officer change (`item_5_02`) | 1393 | 0.971 | 0.970 | 0.971 |
| Charter or bylaw change (`item_5_03`) | 227 | 0.941 | 0.943 | 0.954 |
| Shareholder vote (`item_5_07`) | 594 | 0.995 | 0.994 | 0.990 |
| Regulation FD disclosure (`item_7_01`) | 1412 | 0.807 | 0.804 | 0.810 |
| Other events (`item_8_01`) | 1684 | 0.836 | 0.835 | 0.807 |
| Other item (`other`) | 125 | 0.692 | 0.702 | 0.649 |

## Unseen companies

Only companies that have no filing in the training data.

| Model | Version | Macro F1 | Micro F1 | All labels right | Calibration error | Abstained |
| --- | --- | --- | --- | --- | --- | --- |
| ft | `ft-1f059078fd2e` | 0.803 (0.762 to 0.838) | 0.861 (0.849 to 0.876) | 0.727 (0.705 to 0.752) | 0.023 | 0 of 1226 |
| ft-onnx | `ft-onnx-b9461499c273` | 0.803 (0.762 to 0.839) | 0.861 (0.848 to 0.874) | 0.723 (0.700 to 0.747) | 0.022 | 0 of 1226 |
| ft-chunk | `ft-1f059078fd2e-chunk` | 0.826 (0.784 to 0.858) | 0.856 (0.843 to 0.869) | 0.690 (0.666 to 0.715) | 0.029 | 0 of 1226 |

| Difference | Macro F1 | Reading | Micro F1 | Reading |
| --- | --- | --- | --- | --- |
| ft-onnx minus ft | +0.001 (-0.003 to +0.006) | no clear difference | -0.001 (-0.004 to +0.002) | no clear difference |
| ft-chunk minus ft | +0.023 (-0.009 to +0.059) | no clear difference | -0.006 (-0.015 to +0.005) | no clear difference |
| ft-chunk minus ft-onnx | +0.022 (-0.012 to +0.059) | no clear difference | -0.005 (-0.014 to +0.005) | no clear difference |

| Label | Filings | F1 ft | F1 ft-onnx | F1 ft-chunk |
| --- | --- | --- | --- | --- |
| Material agreement (`item_1_01`) | 165 | 0.845 | 0.831 | 0.841 |
| Agreement terminated (`item_1_02`) | 23 | 0.818 | 0.844 | 0.816 |
| Acquisition or disposal (`item_2_01`) | 9 | 0.375 | 0.375 | 0.588 |
| Earnings results (`item_2_02`) | 294 | 0.970 | 0.970 | 0.949 |
| New debt or obligation (`item_2_03`) | 119 | 0.780 | 0.779 | 0.787 |
| Unregistered share sale (`item_3_02`) | 11 | 0.783 | 0.783 | 0.857 |
| Director or officer change (`item_5_02`) | 284 | 0.973 | 0.973 | 0.972 |
| Charter or bylaw change (`item_5_03`) | 33 | 0.985 | 0.985 | 0.943 |
| Shareholder vote (`item_5_07`) | 119 | 0.996 | 0.992 | 0.996 |
| Regulation FD disclosure (`item_7_01`) | 306 | 0.759 | 0.757 | 0.763 |
| Other events (`item_8_01`) | 341 | 0.777 | 0.781 | 0.755 |
| Other item (`other`) | 17 | 0.571 | 0.571 | 0.643 |

## How `ft` was run

- Version `ft-1f059078fd2e`: the main model. It reads the start and the end of a long filing.
- **On the test split it was scored once before**, for [the main comparison](../comparison.md). It is scored here again only so that the other versions can be compared with it on the same redraws of the filings. The predictions and thresholds are the same ones, and nothing was chosen from this second run. That is why it counts 2 runs and 1 version below.

## How `ft-onnx` was run

- Version `ft-onnx-b9461499c273`: the fine-tuned model `ft-1f059078fd2e` with its weights rounded to 8-bit numbers, run by ONNX Runtime on the CPU. It uses the thresholds of the original.
- **Decided on validation, before the test split:** it may be used in place of the original. It loses 0.17 points of macro F1 there, and the limit was set at 1.0 beforehand.
- **The reason to use it is its size:** the model file is 153 MB against 598 MB. On the Mac it was measured on it is not faster overall, and its server doesn't use less memory: see [the speed measurements](../../benchmarks/onnx.md) and [the record of its speed test](../bench-ft-onnx-b9461499c273-cpu.json).
- The predictions were made on an ARM processor. On other processors the rounding can come out a little differently, and that was not checked for this version.

## How `ft-chunk` was run

- Version `ft-1f059078fd2e-chunk`: the same fine-tuned model, but it reads long filings whole, in windows of 512 tokens that overlap by 128. Each label gets its highest probability from any window. The thresholds were tuned again on validation.
- **Decided on validation, before the test split:** the model that reads the start and the end stays the main one. Reading everything is a draw on macro F1, not better on micro F1, and takes more work for each long filing.

## How to read this

- Macro F1 is the plain average over labels, so rare labels count as much as common ones. Micro F1 counts every label of every filing once.
- Ranges in brackets are 95% intervals from 1,000 random redraws of the filings. In a redraw, a label that no filing has counts as F1 = 0.
- A model scores higher only if the interval of the difference leaves out zero. Both models are scored on the same redraws.
- Filings a model gave no usable answer for stay in, as filings with no label predicted.
- Calibration error is how far probabilities are from what happens, averaged over labels. It doesn't apply to a model that only answers yes or no.

Corpus `9a89eb9dbfd0`, code `772bb4f38ef8`, 2026-12-23T09:15:50+00:00.

Times the test split has been scored so far, this one included: ft: 2 runs, 1 version; ft-onnx: 1 run, 1 version; ft-chunk: 1 run, 1 version. Each is listed in `reports/test-evaluations.jsonl`.
