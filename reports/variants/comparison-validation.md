# Model comparison on the validation split

Thresholds were tuned on these filings, so the scores are a little too good.

## All companies

| Model | Version | Macro F1 | Micro F1 | All labels right | Calibration error | Abstained |
| --- | --- | --- | --- | --- | --- | --- |
| ft | `ft-1f059078fd2e` | 0.856 (0.830 to 0.880) | 0.897 (0.888 to 0.905) | 0.804 (0.790 to 0.819) | 0.016 | 0 of 2922 |
| ft-onnx | `ft-onnx-b9461499c273` | 0.854 (0.827 to 0.878) | 0.895 (0.887 to 0.903) | 0.801 (0.786 to 0.816) | 0.015 | 0 of 2922 |
| ft-chunk | `ft-1f059078fd2e-chunk` | 0.860 (0.835 to 0.883) | 0.891 (0.883 to 0.899) | 0.782 (0.766 to 0.798) | 0.021 | 0 of 2922 |

| Difference | Macro F1 | Reading | Micro F1 | Reading |
| --- | --- | --- | --- | --- |
| ft-onnx minus ft | -0.002 (-0.008 to +0.003) | no clear difference | -0.002 (-0.003 to 0.000) | ft scores higher |
| ft-chunk minus ft | +0.004 (-0.014 to +0.022) | no clear difference | -0.006 (-0.011 to 0.000) | no clear difference |
| ft-chunk minus ft-onnx | +0.006 (-0.013 to +0.024) | no clear difference | -0.004 (-0.010 to +0.002) | no clear difference |

| Label | Filings | F1 ft | F1 ft-onnx | F1 ft-chunk |
| --- | --- | --- | --- | --- |
| Material agreement (`item_1_01`) | 326 | 0.922 | 0.917 | 0.915 |
| Agreement terminated (`item_1_02`) | 42 | 0.815 | 0.829 | 0.782 |
| Acquisition or disposal (`item_2_01`) | 14 | 0.710 | 0.710 | 0.714 |
| Earnings results (`item_2_02`) | 664 | 0.974 | 0.974 | 0.967 |
| New debt or obligation (`item_2_03`) | 209 | 0.852 | 0.851 | 0.829 |
| Unregistered share sale (`item_3_02`) | 25 | 0.667 | 0.638 | 0.863 |
| Director or officer change (`item_5_02`) | 684 | 0.976 | 0.973 | 0.973 |
| Charter or bylaw change (`item_5_03`) | 159 | 0.975 | 0.975 | 0.985 |
| Shareholder vote (`item_5_07`) | 289 | 0.988 | 0.988 | 0.991 |
| Regulation FD disclosure (`item_7_01`) | 676 | 0.796 | 0.794 | 0.801 |
| Other events (`item_8_01`) | 813 | 0.831 | 0.827 | 0.813 |
| Other item (`other`) | 51 | 0.766 | 0.774 | 0.686 |

## Unseen companies

Only companies that have no filing in the training data.

| Model | Version | Macro F1 | Micro F1 | All labels right | Calibration error | Abstained |
| --- | --- | --- | --- | --- | --- | --- |
| ft | `ft-1f059078fd2e` | 0.782 (0.690 to 0.836) | 0.858 (0.841 to 0.876) | 0.735 (0.703 to 0.768) | 0.025 | 0 of 741 |
| ft-onnx | `ft-onnx-b9461499c273` | 0.780 (0.689 to 0.834) | 0.856 (0.839 to 0.873) | 0.733 (0.703 to 0.764) | 0.026 | 0 of 741 |
| ft-chunk | `ft-1f059078fd2e-chunk` | 0.849 (0.685 to 0.887) | 0.866 (0.850 to 0.882) | 0.733 (0.702 to 0.764) | 0.026 | 0 of 741 |

| Difference | Macro F1 | Reading | Micro F1 | Reading |
| --- | --- | --- | --- | --- |
| ft-onnx minus ft | -0.002 (-0.005 to 0.000) | ft scores higher | -0.002 (-0.006 to +0.001) | no clear difference |
| ft-chunk minus ft | +0.067 (-0.017 to +0.114) | no clear difference | +0.008 (-0.005 to +0.021) | no clear difference |
| ft-chunk minus ft-onnx | +0.069 (-0.014 to +0.116) | no clear difference | +0.010 (-0.002 to +0.022) | no clear difference |

| Label | Filings | F1 ft | F1 ft-onnx | F1 ft-chunk |
| --- | --- | --- | --- | --- |
| Material agreement (`item_1_01`) | 68 | 0.886 | 0.878 | 0.851 |
| Agreement terminated (`item_1_02`) | 12 | 0.750 | 0.750 | 0.609 |
| Acquisition or disposal (`item_2_01`) | 1 | 0.667 | 0.667 | 1.000 |
| Earnings results (`item_2_02`) | 248 | 0.970 | 0.970 | 0.967 |
| New debt or obligation (`item_2_03`) | 44 | 0.750 | 0.742 | 0.771 |
| Unregistered share sale (`item_3_02`) | 3 | 0.286 | 0.286 | 0.800 |
| Director or officer change (`item_5_02`) | 134 | 0.954 | 0.950 | 0.970 |
| Charter or bylaw change (`item_5_03`) | 30 | 0.947 | 0.947 | 0.984 |
| Shareholder vote (`item_5_07`) | 61 | 0.975 | 0.975 | 0.984 |
| Regulation FD disclosure (`item_7_01`) | 153 | 0.669 | 0.663 | 0.686 |
| Other events (`item_8_01`) | 221 | 0.809 | 0.809 | 0.810 |
| Other item (`other`) | 12 | 0.727 | 0.727 | 0.762 |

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

Corpus `9a89eb9dbfd0`, code `116f54ba1971`, 2026-12-23T06:08:09+00:00.
