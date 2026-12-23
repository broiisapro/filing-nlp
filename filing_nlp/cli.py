"""The `filing-nlp` command.

Every command and option is declared here. The work lives in other modules, each
with `run(args: argparse.Namespace) -> int`, imported only when its command is
called so that `--help` stays fast. An option that defaults to None is left to
the module: it uses its config file's value or its own default.
"""

import argparse
import importlib
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass

SPLITS = ("train", "validation", "test")
TASKS = ("events", "guidance")
MODES = ("recorded", "live", "mock")
CORPUS = "data/corpus.parquet"

AddOptions = Callable[[argparse.ArgumentParser], None]


@dataclass(frozen=True)
class Command:
    module: str
    help: str
    add_options: AddOptions


def positive(text: str) -> int:
    value = int(text)
    if value <= 0:
        raise argparse.ArgumentTypeError(f"must be above 0, got {value}")
    return value


def names(text: str) -> list[str]:
    """A comma-separated list such as `tfidf,llm,ft`."""
    found = [name.strip() for name in text.split(",") if name.strip()]
    if not found:
        raise argparse.ArgumentTypeError("expected at least one name")
    return found


def _corpus(parser: argparse.ArgumentParser, default: str | None = CORPUS) -> None:
    parser.add_argument("--corpus", default=default, help="corpus.parquet to read")


def _split(parser: argparse.ArgumentParser, choices: tuple[str, ...] = SPLITS) -> None:
    parser.add_argument("--split", choices=choices, default="test")


def _out(parser: argparse.ArgumentParser, default: str | None = None) -> None:
    """Without a default, `--out` is required."""
    parser.add_argument("--out", default=default, required=default is None, help="where to write")


def _model(parser: argparse.ArgumentParser, help: str = "saved model") -> None:
    parser.add_argument("--model", required=True, help=help)


def _task(parser: argparse.ArgumentParser, default: str = "events") -> None:
    parser.add_argument("--task", choices=TASKS, default=default)


def _mode(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--mode",
        choices=MODES,
        default="recorded",
        help="replay recordings (default), call the LLM, or use a fake",
    )
    parser.add_argument("--max-calls", type=positive, help="most live calls; required with live")


def _offline(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--offline", action="store_true", help="read fixtures, never the network")
    parser.add_argument("--fixtures", default="tests/fixtures/sec", help="offline filings")


def _fetch(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--universe", default="configs/universe.csv", help="companies to fetch")
    _out(parser, "data")
    _offline(parser)
    _task(parser)


def _build_corpus(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--data", default="data", help="folder of fetched filings")
    _out(parser, "data")
    _offline(parser)
    _task(parser)


def _eval(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--models", type=names, required=True, help="such as tfidf,llm,ft")
    _corpus(parser)
    _split(parser)
    parser.add_argument("--preds", default="preds", help="folder of predictions files")
    parser.add_argument(
        "--sample-from",
        metavar="MODEL",
        help="score every model on only the filings this one has answers for",
    )
    _out(parser, "reports")
    _task(parser)
    parser.add_argument(
        "--labels",
        help="labels of the listed test releases, for the guidance task (default: the committed ones)",
    )
    # The former name, still accepted and left out of the help.
    parser.add_argument("--gold", dest="labels", help=argparse.SUPPRESS)
    _mode(parser)


def _errors(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--models", type=names, required=True, help="such as tfidf,llm,ft")
    _corpus(parser)
    _split(parser)
    parser.add_argument("--preds", default="preds", help="folder of predictions files")
    _out(parser, "reports")


def _train(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--config", default="configs/train.yaml")
    _corpus(parser, default=None)
    parser.add_argument("--out", help="model folder to write")


def _predict(parser: argparse.ArgumentParser) -> None:
    _model(parser)
    _corpus(parser)
    _split(parser, choices=(*SPLITS, "all"))
    _out(parser)
    parser.add_argument(
        "--long-docs",
        choices=("head-tail", "chunk"),
        default="head-tail",
        help="how to fit documents longer than the model reads",
    )


def _predict_llm(parser: argparse.ArgumentParser) -> None:
    _corpus(parser)
    _split(parser)
    _out(parser)
    _task(parser)
    _mode(parser)
    parser.add_argument("--recordings", help="folder of recorded replies")


def _cost(parser: argparse.ArgumentParser) -> None:
    _corpus(parser)
    parser.add_argument("--recordings", help="folder of recorded replies")
    parser.add_argument("--pricing", default="configs/pricing.yaml")
    _out(parser, "reports")


def _serve(parser: argparse.ArgumentParser) -> None:
    _model(parser, help="saved model, or `stub`")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=positive, default=8080)
    parser.add_argument("--data", help="where filings asked for by accession number are kept")


def _bench(parser: argparse.ArgumentParser) -> None:
    _model(parser, help="saved model folder, stub or tfidf")
    _corpus(parser)
    parser.add_argument("--batch-size", type=positive)
    _out(parser, "reports")


def _label_tool(parser: argparse.ArgumentParser) -> None:
    _task(parser, default="guidance")
    parser.add_argument("--sample", type=positive, default=300, help="documents to label")
    parser.add_argument("--data", default="data", help="folder of fetched filings")
    _corpus(parser)
    _out(parser)


def _export_onnx(parser: argparse.ArgumentParser) -> None:
    _model(parser)
    parser.add_argument("--int8", action="store_true", help="quantize to int8")
    _out(parser)


def _index(parser: argparse.ArgumentParser) -> None:
    _corpus(parser)
    _out(parser, "artifacts/index")


def _search(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--index", default="artifacts/index", help="folder written by `index`")
    _corpus(parser)
    _mode(parser)


def _ask(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("question")
    _search(parser)
    parser.add_argument("--top-k", type=positive, default=5, help="passages to retrieve")


def _ask_eval(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--questions", required=True, help="questions with expected filings")
    _search(parser)
    _out(parser, "reports")


COMMANDS = {
    "fetch": Command("filing_nlp.corpus.fetch", "download filings from SEC EDGAR", _fetch),
    "build-corpus": Command(
        "filing_nlp.corpus.build", "clean, label and split the filings", _build_corpus
    ),
    "train": Command("filing_nlp.models.finetune", "fine-tune the encoder", _train),
    "predict": Command("filing_nlp.models.predict", "predict with a saved model", _predict),
    "predict-llm": Command(
        "filing_nlp.models.llm_zero_shot", "predict with the LLM baseline", _predict_llm
    ),
    "eval": Command("filing_nlp.eval.report", "score and compare models", _eval),
    "errors": Command("filing_nlp.analysis.errors", "list the most confident mistakes", _errors),
    "cost": Command("filing_nlp.cost", "compare cost per 1,000 documents", _cost),
    "serve": Command("filing_nlp.serve.api", "serve the classifier over HTTP", _serve),
    "bench": Command("filing_nlp.bench", "measure latency and throughput", _bench),
    "export-onnx": Command("filing_nlp.models.export_onnx", "export a model to ONNX", _export_onnx),
    "label-tool": Command("filing_nlp.labeling.tool", "label documents by hand", _label_tool),
    "index": Command("filing_nlp.index.build", "index the corpus for search", _index),
    "ask": Command("filing_nlp.retrieval.ask", "find filings that answer a question", _ask),
    "ask-eval": Command("filing_nlp.eval.retrieval", "score search on set questions", _ask_eval),
}


def build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--device", choices=("cpu", "mps"), help="where to run models")
    common.add_argument("--seed", type=int)
    common.add_argument("--limit", type=positive, help="use at most this many items")

    parser = argparse.ArgumentParser(
        prog="filing-nlp",
        description="Classify what an SEC 8-K filing is about from its text alone.",
        allow_abbrev=False,
    )
    subparsers = parser.add_subparsers(dest="command", metavar="command")
    for name, command in COMMANDS.items():
        subparser = subparsers.add_parser(
            name,
            help=command.help,
            description=command.help,
            parents=[common],
            allow_abbrev=False,
        )
        command.add_options(subparser)
    return parser


def _find_run(module: str) -> Callable[[argparse.Namespace], int] | None:
    """The module's `run`, or None if that part has not been written."""
    try:
        loaded = importlib.import_module(module)
    except ModuleNotFoundError as error:
        # Only the module itself or a package above it. A missing library is a real error.
        if error.name and (module == error.name or module.startswith(f"{error.name}.")):
            return None
        raise
    return getattr(loaded, "run", None)


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help(sys.stderr)
        return 2
    if getattr(args, "mode", None) == "live" and args.max_calls is None:
        parser.error("--mode live needs --max-calls")
    run = _find_run(COMMANDS[args.command].module)
    if run is None:
        print(f"filing-nlp {args.command}: not available yet", file=sys.stderr)
        return 2
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
