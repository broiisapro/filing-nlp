# The final model as ONNX and int8

**int8 makes the model file a quarter of the size and costs 0.17 points of macro-F1 on validation, but it is
not faster on this Mac: 154 ms a filing, against 135 ms for PyTorch.** The limit for the loss, set
beforehand, was 1 point.

The final model (`ft-1f059078fd2e`, see `real-run.md`) exported to ONNX, once as it is and once with its
weights stored as 8-bit whole numbers. Scores are on the 2,922 validation filings, each model with the same
thresholds.

| | PyTorch | ONNX | ONNX int8 |
|---|---|---|---|
| Model file | 598 MB | 602 MB | 153 MB |
| Macro-F1 | 0.8559 | not run on all filings | 0.8542 |
| Micro-F1 | 0.8967 | not run on all filings | 0.8949 |

- The plain export gives PyTorch's answers: during the export check, raw scores differ by 1.4e-5 at most.
- int8 moves a probability by 0.0016 on average, by over 0.04 in one case of a hundred, and by 0.30 at most.
  43 of the 2,922 filings end up with a different set of labels.

## Speed

One filing at a time on the CPU of an Apple M5 (10 cores), torch 2.16.0, onnxruntime 1.32.0, 23 December
2026. 30 validation filings, 3 rounds, the models taking turns. The baseline is there for scale.

| | Filling 512 tokens, median | 95th percentile | As they are, median | 95th percentile |
|---|---|---|---|---|
| PyTorch | **135 ms** | 158 ms | 150 ms | 666 ms |
| ONNX | 170 ms | 202 ms | 169 ms | 294 ms |
| ONNX int8 | 154 ms | 185 ms | 159 ms | 353 ms |
| TF-IDF | 1.5 ms | 2.9 ms | 1.3 ms | 5.3 ms |

The load average was 4.9 before and 5.7 after the first two columns. During the last two it rose from 4.9 to
12.3, so other work slowed those down: do not rely on them.

Taking turns is not the reason. With each model alone in its own process, on filings filling 512 tokens,
int8 took 189 ms and PyTorch 129 ms, and with four threads 146 ms and 119 ms. A second round of the same was
disturbed by other work.

A profile shows why int8 gains so little: it only speeds up the large matrix multiplications. They go from
about 74 to 67 ms of a run. The rest, about 100 ms of masking, normalization and softmax, stays as it was.

So on this Mac the reason to use int8 is its size. Speed on an x86 server was not measured and may well differ.

## int8 can be wrong on some processors, without an error

The first int8 export worked on this Mac and gave wrong answers on some x86 machines. Older x86 processors,
those without the VNNI instructions, add two 8-bit products in a 16-bit number. With weights of up to 127 the
sum can reach 64,770, and the most that fits is 32,767. The result is cut off and nothing reports it.

The export now keeps weights within 64 (`reduce_range=True`), so the sum is at most 32,640 and always fits.
A test reads the stored weights, so it finds the fault on any machine. Difference from the exact model:

| Model, processor | Before | After |
|---|---|---|
| Tiny test model, x86 without VNNI, largest | 0.114 | 0.007 |
| An earlier training run's model, x86 without VNNI, mean | 0.496 | 0.013 |
| The same model, this Mac, mean | 0.0012 | 0.0013 |

The x86 rows come from an emulated processor and an older ONNX Runtime (1.23.2), because the pinned 1.32.0
has no build for Intel Macs. **The final int8 model has not been run on a real x86 machine.** Before serving
it on one, compare its answers with the PyTorch model there.

## Which export the scores belong to

A model's version is the start of its file's SHA-256. Exporting the same folder again gives the same version,
which was checked with two int8 exports of the final model (`ft-onnx-bca96f8b349f` both times) on one Mac with
the pinned packages. Another machine or other package versions may give another one.

**The numbers on this page and in `reports/variants` belong to an older export, `ft-onnx-b9461499c273`, which
can no longer be made. Its file is kept privately and isn't published.** A new export has another version and can
differ slightly. At the time, every export could get a new version: the order of two steps in the graph was
random, and the file held stack traces with folder names. Both are gone, which also makes the int8 file 2.7 MB
smaller. The weights are the same bytes, and on 10 made-up inputs the old and the new file gave exactly the same
raw scores.

## Run it again

```
uv run filing-nlp export-onnx --model <folder> --out <folder>-onnx
uv run filing-nlp export-onnx --model <folder> --int8 --out <folder>-int8
uv run python benchmarks/onnx_speed.py --corpus <corpus.parquet> --models <folder> <folder>-onnx <folder>-int8 --filings 30 --quiet 5
```
