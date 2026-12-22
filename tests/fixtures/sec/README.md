# Test filings

50 real 8-K filings from SEC EDGAR, laid out exactly like a real download, so tests can run without a network.

- `accessions.txt`: which filings, as company number and accession number.
- `universe.csv`: their companies, in the order of `configs/universe.csv`.
- `raw/www.sec.gov/…`: the documents, unchanged.
- `raw/data.sec.gov/…`: SEC's lists of filings, cut down to these 50 rows and the fields that are read. Everything left is as SEC sent it, including which list a filing is in.
- `manifest.jsonl`: URL, path, hash, size and download time of each file.

To add a filing, add its line to `accessions.txt`, make sure it's in a real download, and run:

```
uv run python tests/fixtures/sec/make.py ~/.cache/filing-nlp/data
```
