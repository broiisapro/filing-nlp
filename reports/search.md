# Search: are the right filings found?

| Questions | Number | Recall@5 |
| --- | --- | --- |
| All questions | 50 | 0.890 (0.810 to 0.960) |
| Company named in the question | 25 | 1.000 (1.000 to 1.000) |
| Company not named | 25 | 0.780 (0.620 to 0.920) |

Recall@5 is the share of the expected filings among the first five found, averaged over the questions. Ranges in brackets are 95% intervals from 1,000 random redraws of the questions.

The expected filings are from 2019 to 2023. Every passage found was checked: it is in its filing word for word.

Company named in the question: with 25 questions, up to 14% of such questions could still go wrong. The interval can't show that, because none did here.

Every question has an answer in these filings. What the search does when there is none is not measured.

## Not found

| Question | Expected |
| --- | --- |
| Which mining company got its banks to loosen a debt limit on its credit line in November 2019? | 0000831259-19-000041 |
| Which warehouse owner sold bonds in Japanese yen in June 2021? | 0001104659-21-086264 |
| Which disk drive maker raised its profit forecast because it now spreads the cost of its equipment over more years? | 0001193125-19-247385 |
| Which broker's vice chairman set up a plan in 2020 to sell a million of his shares? | 0001381197-20-000051 |

20,827 filings searched, corpus `9a89eb9dbfd0`, model `BAAI/bge-small-en-v1.5`, code `116f54ba1971`, 2026-12-23T06:08:26+00:00.
