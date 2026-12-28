# Guidance in press releases: models against a language model's labels

**A language model made these labels, not a person.** Every score below is agreement with a language model's labels. It doesn't show how often a person would agree.

| Model | Version | Same label as a language model | Kappa | Macro F1 | No answer |
| --- | --- | --- | --- | --- | --- |
| most-common | `always-initiated` | 0.300 (0.247 to 0.353) | 0.000 (0.000 to 0.000) | 0.092 (0.079 to 0.104) | 0 of 300 |
| keyword-rule | `rule-fff5a877a73f` | 0.633 (0.577 to 0.687) | 0.508 (0.431 to 0.578) | 0.523 (0.478 to 0.566) | 0 of 300 |
| ft-guidance | `ft-2a74b9259a13` | 0.737 (0.683 to 0.783) | 0.654 (0.584 to 0.714) | 0.656 (0.588 to 0.714) | 0 of 300 |

| Label | Releases | F1 most-common | F1 keyword-rule | F1 ft-guidance |
| --- | --- | --- | --- | --- |
| raised | 77 | 0.000 | 0.809 | 0.761 |
| lowered | 13 | 0.000 | 0.000 | 0.278 |
| maintained | 48 | 0.000 | 0.605 | 0.634 |
| initiated | 90 | 0.462 | 0.550 | 0.758 |
| none | 72 | 0.000 | 0.649 | 0.848 |

`lowered` has only 13 of the 300 releases, so its F1 is rough, and macro F1 counts it as much as the others.

`most-common` gives every release the label that is most common among these labels. It had to see them to know which, so it is the best that one fixed answer can do, and its kappa is always 0.

`keyword-rule` looks for wording such as "raises guidance". It was written from releases of the training split and committed with its answers before any of these labels had been looked at. The labelling had started seconds earlier.

## How the labels were made

Two language models each labelled every release, neither seeing the other's answer. Where they differed, the first of them read the release again with both answers and settled it.

- The two passes gave the same label for 286 of 300 releases (95.3%). Cohen's kappa between them is 0.939 (0.906 to 0.969).
- 14 releases were settled: 12 as the first pass had it, 2 as the second had it, 0 as neither. The model that settled them is the one of the first pass, so it was judging its own answers.
- Both models come from the same maker and can make the same mistakes. High agreement doesn't show that the labels are right. No person has checked them.

Rows are the first pass, columns the second.

| First pass | raised | lowered | maintained | initiated | none |
| --- | --- | --- | --- | --- | --- |
| raised | 70 | 0 | 7 | 2 | 0 |
| lowered | 0 | 10 | 2 | 1 | 0 |
| maintained | 0 | 0 | 46 | 0 | 0 |
| initiated | 0 | 1 | 0 | 88 | 1 |
| none | 0 | 0 | 0 | 0 | 72 |

## most-common

Rows are a language model's labels, columns the model's.

| Label by a language model | raised | lowered | maintained | initiated | none | no answer |
| --- | --- | --- | --- | --- | --- | --- |
| raised | 0 | 0 | 0 | 77 | 0 | 0 |
| lowered | 0 | 0 | 0 | 13 | 0 | 0 |
| maintained | 0 | 0 | 0 | 48 | 0 | 0 |
| initiated | 0 | 0 | 0 | 90 | 0 | 0 |
| none | 0 | 0 | 0 | 72 | 0 | 0 |

## keyword-rule

Rows are a language model's labels, columns the model's.

| Label by a language model | raised | lowered | maintained | initiated | none | no answer |
| --- | --- | --- | --- | --- | --- | --- |
| raised | 53 | 0 | 2 | 16 | 6 | 0 |
| lowered | 0 | 0 | 3 | 6 | 4 | 0 |
| maintained | 1 | 0 | 23 | 15 | 9 | 0 |
| initiated | 0 | 0 | 0 | 52 | 38 | 0 |
| none | 0 | 0 | 0 | 10 | 62 | 0 |

## ft-guidance

Rows are a language model's labels, columns the model's.

| Label by a language model | raised | lowered | maintained | initiated | none | no answer |
| --- | --- | --- | --- | --- | --- | --- |
| raised | 51 | 9 | 4 | 11 | 2 | 0 |
| lowered | 2 | 5 | 3 | 2 | 1 | 0 |
| maintained | 1 | 6 | 26 | 11 | 4 | 0 |
| initiated | 3 | 2 | 1 | 72 | 12 | 0 |
| none | 0 | 1 | 0 | 4 | 67 | 0 |

## How to read this

- Kappa is agreement beyond chance: 0 is what guessing with the same label shares would reach, 1 is the same label every time.
- Macro F1 is the plain average over the five labels, so rare ones count as much as common ones.
- Ranges in brackets are 95% intervals from 1,000 random redraws of the releases. They cover the choice of releases, not mistakes in the labels.
- A release without a usable answer stays in and counts as wrong.

Labels `83b90ff3ae94`, code `8b2192b0b786`, 2026-12-28T13:16:30+00:00.
