"""`filing-nlp cost`: the LLM baseline's cost per 1,000 filings beside local time.

Usage counts come from the recorded answers, the price from `configs/pricing.yaml`, and
local speed from the reports `filing-nlp bench` leaves in the output folder. Nothing here
calls a model.
"""

import argparse
import datetime
import json
import sys
from pathlib import Path
from typing import Any, Self

import polars as pl
import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from filing_nlp import schemas
from filing_nlp.llm.recordings import (
    DEFAULT_FOLDER,
    Record,
    RecordingError,
    newest_per_filing,
    read_folder,
)


class PriceError(ValueError):
    """The price file cannot be used."""


class Price(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    model: str | None = None
    input_usd_per_million: float | None = Field(default=None, ge=0)
    output_usd_per_million: float | None = Field(default=None, ge=0)
    source: str | None = None
    checked_on: datetime.date | None = None
    # Input tokens a command-line client adds to every request with text of its own. The
    # recorded counts include them; the cost of our own prompt does not.
    added_input_tokens: int = Field(default=0, ge=0)

    @model_validator(mode="after")
    def all_or_nothing(self) -> Self:
        parts = (
            self.input_usd_per_million,
            self.output_usd_per_million,
            self.source,
            self.checked_on,
        )
        priced = parts[0] is not None or parts[1] is not None
        if priced and any(part is None or part == "" for part in parts):
            raise ValueError("a price needs both numbers, a source and the date it was checked")
        return self

    @property
    def is_set(self) -> bool:
        return self.input_usd_per_million is not None

    def usd(self, read: float, written: float) -> float | None:
        if self.input_usd_per_million is None or self.output_usd_per_million is None:
            return None
        total = read * self.input_usd_per_million + written * self.output_usd_per_million
        return total / 1_000_000


def load_price(path: Path | str) -> Price:
    try:
        content = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        if not isinstance(content, dict) or set(content) != {"llm_baseline"}:
            raise PriceError(f"{path}: expected one entry, llm_baseline")
        return Price.model_validate(content["llm_baseline"])
    except (yaml.YAMLError, ValidationError) as error:
        raise PriceError(f"{path}: {error}") from None


def _only(values: set[str], what: str) -> None:
    if len(values) > 1:
        raise RecordingError(f"the recordings hold more than one {what}; keep one in the folder")


def _test_filings(corpus: Path) -> set[str] | None:
    if not corpus.is_file():
        return None
    return set(schemas.read_corpus(corpus).filter(pl.col("split") == "test")["accession"])


def _local_times(folder: Path) -> list[dict[str, Any]]:
    """Seconds per 1,000 filings: the same number as the benchmark's milliseconds per filing."""
    rows: list[dict[str, Any]] = []
    for path in sorted(folder.glob("bench-*.json")):
        bench = json.loads(path.read_text(encoding="utf-8"))
        if bench["model_version"] == "stub":
            continue
        rows += [
            {
                "model_version": bench["model_version"],
                "device": bench["device"],
                "batch_size": result["batch_size"],
                "seconds_per_1000_filings": result["ms_per_document"],
                "busy": bench["busy"],
            }
            for result in bench["results"]
        ]
    return rows


def summarise(records: list[Record], price: Price, test: set[str] | None) -> dict[str, Any]:
    real = [record for record in records if not record.made_up]
    _only({record.model for record in real}, "model")
    _only({record.prompt_hash for record in real}, "prompt")
    counted = [record for record in real if record.input_tokens]

    read = written = per_thousand = split = None
    if counted:
        own = [max(record.input_tokens - price.added_input_tokens, 0) for record in counted]
        read = sum(own) / len(counted)
        written = sum(record.output_tokens for record in counted) / len(counted)
        per_filing = price.usd(read, written)
        if per_filing is not None:
            per_thousand = per_filing * 1000
        if test is not None:
            split = {
                "filings": len(test),
                "recorded": sum(record.accession in test for record in counted),
                "usd": None if per_filing is None else per_filing * len(test),
            }
    return {
        "model": real[0].model if real else None,
        "filings_counted": len(counted),
        "answers_without_counts": len(real) - len(counted),
        "made_up_answers_ignored": len(records) - len(real),
        "input_tokens_per_filing": read,
        "client_added_input_tokens": price.added_input_tokens,
        "output_tokens_per_filing": written,
        "price": price.model_dump(mode="json") if price.is_set else None,
        "usd_per_1000_filings": per_thousand,
        "test_split": split,
    }


def _money(usd: float | None) -> str:
    if usd is None:
        return "price not set"
    return f"${usd:.3f}" if usd == 0 or usd >= 0.001 else f"${usd:.2g}"


def markdown(report: dict[str, Any]) -> str:
    lines = ["# Cost per 1,000 filings", "", "## LLM baseline", ""]
    price = report["price"]
    if not report["filings_counted"]:
        lines.append("There are no recorded answers with usage counts yet.")
    else:
        lines += [
            f"- Filings counted: {report['filings_counted']}",
            f"- Tokens per filing: {report['input_tokens_per_filing']:,.0f} in, "
            f"{report['output_tokens_per_filing']:,.0f} out",
            f"- Cost per 1,000 filings: {_money(report['usd_per_1000_filings'])}",
        ]
        if added := report["client_added_input_tokens"]:
            lines.append(
                f"- The client adds about {added:,} input tokens of its own to every request. "
                "They are left out of these figures"
            )
        if split := report["test_split"]:
            lines.append(
                f"- Whole test split ({split['filings']:,} filings, {split['recorded']:,} "
                f"recorded): {_money(split['usd'])}"
            )
        if price:
            lines.append(f"- Price checked on {price['checked_on']}: {price['source']}")
            lines.append(
                "- This is what the same tokens would cost at that price: our own prompt and "
                "the reply, thinking included. It is not a record of money paid"
            )
            if price["model"] and price["model"] != report["model"]:
                lines.append(
                    f"- Warning: the price is for {price['model']}, "
                    f"the answers came from {report['model']}."
                )
    if report["answers_without_counts"]:
        lines.append(
            f"- Answers without usage counts, left out: {report['answers_without_counts']}"
        )
    if report["made_up_answers_ignored"]:
        lines.append(f"- Made-up answers, ignored: {report['made_up_answers_ignored']}")

    lines += ["", "## Local models", ""]
    if not report["local"]:
        lines.append("Not measured yet: run `filing-nlp bench` on a saved model.")
    for row in report["local"]:
        note = " (measured on a busy machine)" if row["busy"] else ""
        lines.append(
            f"- {row['model_version']} on {row['device']}, batch {row['batch_size']}: "
            f"{row['seconds_per_1000_filings']:,.1f} s per 1,000 filings{note}"
        )
    return "\n".join(lines) + "\n"


def run(args: argparse.Namespace) -> int:
    out = Path(args.out)
    try:
        price = load_price(args.pricing)
        found, _ = read_folder(args.recordings or DEFAULT_FOLDER)
        records = sorted(newest_per_filing(found).values(), key=lambda record: record.accession)
        report = summarise(records[: args.limit], price, _test_filings(Path(args.corpus)))
        report["local"] = _local_times(out)
    except (OSError, ValueError, KeyError, RecordingError, pl.exceptions.PolarsError) as error:
        print(f"filing-nlp cost: {error}", file=sys.stderr)
        return 1

    text = markdown(report)
    out.mkdir(parents=True, exist_ok=True)
    (out / "cost.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    (out / "cost.md").write_text(text, encoding="utf-8")
    print(text, end="")
    return 0
