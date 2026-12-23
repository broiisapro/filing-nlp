# Model comparison on the test split

`tfidf-first-200` reads only the first 200 characters of each filing. It is there to catch leaks: if it did nearly as well as `tfidf`, the start of the text would be giving the labels away.

## All companies

| Model | Version | Macro F1 | Micro F1 | All labels right | Calibration error | Abstained |
| --- | --- | --- | --- | --- | --- | --- |
| tfidf | `tfidf-9213cbd15ebb` | 0.799 (0.782 to 0.813) | 0.842 (0.836 to 0.848) | 0.654 (0.642 to 0.667) | 0.061 | 0 of 5782 |
| tfidf-first-200 | `tfidf-13c2362399b0` | 0.662 (0.642 to 0.680) | 0.778 (0.770 to 0.785) | 0.588 (0.575 to 0.601) | 0.080 | 0 of 5782 |
| ft | `ft-1f059078fd2e` | 0.837 (0.820 to 0.852) | 0.888 (0.882 to 0.894) | 0.785 (0.774 to 0.796) | 0.016 | 0 of 5782 |
| llm | `llm-a2f85104499a` | 0.854 (0.841 to 0.865) | 0.875 (0.868 to 0.881) | 0.765 (0.754 to 0.775) | not applicable | 1 of 5782 |

| Difference | Macro F1 | Reading | Micro F1 | Reading |
| --- | --- | --- | --- | --- |
| tfidf-first-200 minus tfidf | -0.136 (-0.157 to -0.117) | tfidf scores higher | -0.065 (-0.071 to -0.058) | tfidf scores higher |
| ft minus tfidf | +0.038 (+0.021 to +0.053) | ft scores higher | +0.046 (+0.040 to +0.052) | ft scores higher |
| llm minus tfidf | +0.055 (+0.040 to +0.071) | llm scores higher | +0.032 (+0.026 to +0.039) | llm scores higher |
| ft minus tfidf-first-200 | +0.174 (+0.152 to +0.195) | ft scores higher | +0.111 (+0.103 to +0.117) | ft scores higher |
| llm minus tfidf-first-200 | +0.192 (+0.172 to +0.212) | llm scores higher | +0.097 (+0.089 to +0.105) | llm scores higher |
| llm minus ft | +0.017 (+0.001 to +0.034) | llm scores higher | -0.014 (-0.020 to -0.007) | ft scores higher |

| Label | Filings | F1 tfidf | F1 tfidf-first-200 | F1 ft | F1 llm |
| --- | --- | --- | --- | --- | --- |
| Material agreement (`item_1_01`) | 695 | 0.847 | 0.755 | 0.872 | 0.833 |
| Agreement terminated (`item_1_02`) | 84 | 0.538 | 0.415 | 0.769 | 0.768 |
| Acquisition or disposal (`item_2_01`) | 47 | 0.629 | 0.455 | 0.591 | 0.662 |
| Earnings results (`item_2_02`) | 1223 | 0.916 | 0.949 | 0.970 | 0.962 |
| New debt or obligation (`item_2_03`) | 476 | 0.858 | 0.752 | 0.854 | 0.790 |
| Unregistered share sale (`item_3_02`) | 80 | 0.750 | 0.416 | 0.740 | 0.925 |
| Director or officer change (`item_5_02`) | 1393 | 0.957 | 0.903 | 0.971 | 0.982 |
| Charter or bylaw change (`item_5_03`) | 227 | 0.914 | 0.689 | 0.941 | 0.968 |
| Shareholder vote (`item_5_07`) | 594 | 0.995 | 0.934 | 0.995 | 0.991 |
| Regulation FD disclosure (`item_7_01`) | 1412 | 0.712 | 0.606 | 0.807 | 0.759 |
| Other events (`item_8_01`) | 1684 | 0.787 | 0.730 | 0.836 | 0.816 |
| Other item (`other`) | 125 | 0.679 | 0.342 | 0.692 | 0.791 |

## Unseen companies

Only companies that have no filing in the training data.

| Model | Version | Macro F1 | Micro F1 | All labels right | Calibration error | Abstained |
| --- | --- | --- | --- | --- | --- | --- |
| tfidf | `tfidf-9213cbd15ebb` | 0.740 (0.694 to 0.776) | 0.820 (0.808 to 0.833) | 0.588 (0.561 to 0.615) | 0.064 | 0 of 1226 |
| tfidf-first-200 | `tfidf-13c2362399b0` | 0.604 (0.551 to 0.652) | 0.756 (0.739 to 0.771) | 0.536 (0.509 to 0.563) | 0.077 | 0 of 1226 |
| ft | `ft-1f059078fd2e` | 0.803 (0.762 to 0.838) | 0.861 (0.849 to 0.876) | 0.727 (0.705 to 0.752) | 0.023 | 0 of 1226 |
| llm | `llm-a2f85104499a` | 0.840 (0.804 to 0.868) | 0.880 (0.867 to 0.894) | 0.772 (0.749 to 0.795) | not applicable | 0 of 1226 |

| Difference | Macro F1 | Reading | Micro F1 | Reading |
| --- | --- | --- | --- | --- |
| tfidf-first-200 minus tfidf | -0.136 (-0.183 to -0.087) | tfidf scores higher | -0.065 (-0.080 to -0.050) | tfidf scores higher |
| ft minus tfidf | +0.062 (+0.016 to +0.108) | ft scores higher | +0.041 (+0.029 to +0.054) | ft scores higher |
| llm minus tfidf | +0.100 (+0.061 to +0.142) | llm scores higher | +0.060 (+0.047 to +0.074) | llm scores higher |
| ft minus tfidf-first-200 | +0.199 (+0.150 to +0.252) | ft scores higher | +0.106 (+0.090 to +0.122) | ft scores higher |
| llm minus tfidf-first-200 | +0.236 (+0.188 to +0.283) | llm scores higher | +0.124 (+0.107 to +0.142) | llm scores higher |
| llm minus ft | +0.037 (-0.003 to +0.078) | no clear difference | +0.018 (+0.005 to +0.031) | llm scores higher |

| Label | Filings | F1 tfidf | F1 tfidf-first-200 | F1 ft | F1 llm |
| --- | --- | --- | --- | --- | --- |
| Material agreement (`item_1_01`) | 165 | 0.842 | 0.731 | 0.845 | 0.856 |
| Agreement terminated (`item_1_02`) | 23 | 0.485 | 0.353 | 0.818 | 0.745 |
| Acquisition or disposal (`item_2_01`) | 9 | 0.588 | 0.500 | 0.375 | 0.560 |
| Earnings results (`item_2_02`) | 294 | 0.935 | 0.959 | 0.970 | 0.983 |
| New debt or obligation (`item_2_03`) | 119 | 0.802 | 0.740 | 0.780 | 0.800 |
| Unregistered share sale (`item_3_02`) | 11 | 0.400 | 0.167 | 0.783 | 0.917 |
| Director or officer change (`item_5_02`) | 284 | 0.960 | 0.917 | 0.973 | 0.981 |
| Charter or bylaw change (`item_5_03`) | 33 | 0.896 | 0.667 | 0.985 | 0.957 |
| Shareholder vote (`item_5_07`) | 119 | 1.000 | 0.934 | 0.996 | 0.996 |
| Regulation FD disclosure (`item_7_01`) | 306 | 0.643 | 0.486 | 0.759 | 0.796 |
| Other events (`item_8_01`) | 341 | 0.762 | 0.694 | 0.777 | 0.798 |
| Other item (`other`) | 17 | 0.571 | 0.100 | 0.571 | 0.690 |

## How `llm` was run

- Model: claude-sonnet-5-6, version `llm-a2f85104499a` here. It got the list of labels and the filing, and no examples. Filings over 3,000 pieces (words and punctuation marks) were cut in the middle.
- It ran through a command-line client on a subscription, on 2026-12-22. Every filing of the test split was asked about once. One answer couldn't be read and counts as an abstention.
- The client doesn't let you set the temperature, so another run may give other answers. The model's reasoning can't be switched off, so it was set to the lowest effort.
- The client adds about 630 tokens of its own to each request: account and machine details and the date, nothing about the labels.
- Cost: $3.60 per 1,000 filings, $20.84 for the split. That is what the same tokens would cost at API prices, counting our prompt and the reply but not the client's own tokens. It isn't money paid. Price from [the model's page](https://platform.claude.com/docs/en/models/sonnet-5-6/overview), 2026-12-22.
- Its speed wasn't measured in a way that can be compared, so this page says nothing about it.
- **Its score may be flattered.** Its maker gives October 2026 as the training cutoff, after every filing in the test split. It may have seen these filings with their item numbers. The other models learned only from filings up to 2022, with thresholds from 2023.

## How to read this

- Macro F1 is the plain average over labels, so rare labels count as much as common ones. Micro F1 counts every label of every filing once.
- Ranges in brackets are 95% intervals from 1,000 random redraws of the filings. In a redraw, a label that no filing has counts as F1 = 0.
- A model scores higher only if the interval of the difference leaves out zero. Both models are scored on the same redraws.
- Filings a model gave no usable answer for stay in, as filings with no label predicted.
- Calibration error is how far probabilities are from what happens, averaged over labels. It doesn't apply to a model that only answers yes or no.

Corpus `9a89eb9dbfd0`, code `7b1387d464da`, 2026-12-23T05:27:44+00:00.

Times the test split has been scored so far, this one included: tfidf: 1 run, 1 version; tfidf-first-200: 1 run, 1 version; ft: 1 run, 1 version; llm: 1 run, 1 version. Each is listed in `reports/test-evaluations.jsonl`.
