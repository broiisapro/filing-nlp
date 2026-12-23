import argparse
import shlex
import shutil
import subprocess
import sys
import types

import pytest

from filing_nlp import cli, schemas

MODULES = {
    "fetch": "filing_nlp.corpus.fetch",
    "build-corpus": "filing_nlp.corpus.build",
    "eval": "filing_nlp.eval.report",
    "errors": "filing_nlp.analysis.errors",
    "train": "filing_nlp.models.finetune",
    "predict": "filing_nlp.models.predict",
    "predict-llm": "filing_nlp.models.llm_zero_shot",
    "cost": "filing_nlp.cost",
    "serve": "filing_nlp.serve.api",
    "bench": "filing_nlp.bench",
    "label-tool": "filing_nlp.labeling.tool",
    "export-onnx": "filing_nlp.models.export_onnx",
    "index": "filing_nlp.index.build",
    "ask": "filing_nlp.retrieval.ask",
    "ask-eval": "filing_nlp.eval.retrieval",
}

# The commands the project has to run, as written.
DOCUMENTED = [
    "fetch --universe configs/universe.csv --out ./data",
    "build-corpus --offline --fixtures tests/fixtures/sec --out /tmp/fx",
    "build-corpus --data ./data --out ./data",
    "eval --corpus /tmp/fx/corpus.parquet --models tfidf --split test",
    "train --config configs/train.yaml",
    "predict --model ./artifacts/model --split test --out ./preds/ft.parquet",
    "predict-llm --mode recorded --split test --out ./preds/llm.parquet",
    "eval --corpus ./data/corpus.parquet --models tfidf,llm,ft --split test",
    "bench --model ./artifacts/model --device cpu",
    "serve --model ./artifacts/model",
    "label-tool --task guidance --sample 300 --out data/labels/guidance_person_labels.jsonl",
    "eval --task guidance --labels data/labels/guidance_model_labels.jsonl --models llm-silver,ft-guidance --mode recorded",
    "eval --task guidance --models most-common,keyword-rule",
    "export-onnx --model ./artifacts/model --int8 --out ./artifacts/model.onnx",
    "eval --models ft,ft-onnx --split test",
    "index --corpus ./data/corpus.parquet --out ./artifacts/index",
    "ask-eval --questions tests/fixtures/retrieval_questions.jsonl --mode recorded",
]


def parse(line: str) -> argparse.Namespace:
    return cli.build_parser().parse_args(shlex.split(line))


@pytest.mark.parametrize("line", DOCUMENTED)
def test_every_documented_line_parses(line: str) -> None:
    assert parse(line).command == line.split()[0]


def test_the_command_table() -> None:
    assert {name: command.module for name, command in cli.COMMANDS.items()} == MODULES


@pytest.mark.parametrize("command", MODULES)
def test_every_command_takes_the_common_options_and_has_help(
    command: str, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as exit_info:
        cli.main([command, "--help"])
    assert exit_info.value.code == 0
    text = capsys.readouterr().out
    for option in ("--device", "--seed", "--limit"):
        assert option in text


def test_values_and_defaults() -> None:
    args = parse("eval --models tfidf,llm --seed 7 --limit 20")
    assert args.models == ["tfidf", "llm"]
    assert (args.split, args.task, args.mode) == ("test", "events", "recorded")
    assert (args.corpus, args.preds, args.out) == ("data/corpus.parquet", "preds", "reports")
    assert (args.seed, args.limit, args.device) == (7, 20, None)
    serve = parse("serve --model stub")
    assert (serve.model, serve.host, serve.port) == ("stub", "127.0.0.1", 8080)
    train = parse("train")
    assert (train.config, train.corpus, train.out) == ("configs/train.yaml", None, None)


def test_eval_can_score_on_the_filings_one_model_answered() -> None:
    assert parse("eval --models tfidf,llm").sample_from is None
    assert parse("eval --models tfidf,llm --sample-from llm").sample_from == "llm"


@pytest.mark.parametrize("command", ["fetch", "build-corpus"])
def test_the_corpus_commands_take_a_task(command: str) -> None:
    assert parse(command).task == "events"
    assert parse(f"{command} --task guidance").task == "guidance"


def test_the_guidance_labels_are_an_option_of_eval(capsys: pytest.CaptureFixture[str]) -> None:
    assert parse("eval --task guidance --models keyword-rule").labels is None
    with pytest.raises(SystemExit):
        cli.main(["eval", "--help"])
    text = capsys.readouterr().out
    assert "--labels" in text
    for word in ("--gold", "hand-labelled", "human"):
        assert word not in text


def test_the_former_name_of_the_labels_option_is_refused() -> None:
    with pytest.raises(SystemExit):
        parse("eval --task guidance --models keyword-rule --gold x.jsonl")


def test_bench_help_says_that_tfidf_can_be_timed(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        cli.main(["bench", "--help"])
    assert "tfidf" in capsys.readouterr().out


def test_splits_match_the_schema() -> None:
    assert cli.SPLITS == schemas.SPLITS


def test_only_predict_can_take_all_splits_at_once() -> None:
    assert parse("predict --model m --out x.parquet --split all").split == "all"
    with pytest.raises(SystemExit):
        parse("eval --models tfidf --split all")


@pytest.mark.parametrize(
    "line",
    [
        "eval --models ,",
        "eval --models tfidf --split dev",
        "predict --split test --out x.parquet",
        "predict-llm --out x.parquet --mode live",
        "ask-eval --questions q.jsonl --mode live",
        "predict-llm --out x.parquet --mode live --max-calls 0",
        "build-corpus --limit -1",
        "bench --model m --device cuda",
        "build-corpus --off",
        "no-such-command",
    ],
)
def test_wrong_usage_exits_two(line: str) -> None:
    with pytest.raises(SystemExit) as exit_info:
        cli.main(shlex.split(line))
    assert exit_info.value.code == 2


def fake_module(monkeypatch: pytest.MonkeyPatch, name: str, code: int) -> list[argparse.Namespace]:
    calls: list[argparse.Namespace] = []
    module = types.ModuleType(name)

    def run(args: argparse.Namespace) -> int:
        calls.append(args)
        return code

    module.run = run  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, name, module)
    return calls


@pytest.mark.parametrize("command", MODULES)
def test_each_command_runs_its_module_and_returns_its_code(
    command: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = fake_module(monkeypatch, MODULES[command], 1)
    line = next((line for line in DOCUMENTED if line.split()[0] == command), None)
    extra = {"errors": "errors --models ft", "cost": "cost", "ask": "ask 'who bought whom'"}
    assert cli.main(shlex.split(line or extra[command])) == 1
    assert [args.command for args in calls] == [command]


def test_live_mode_with_a_call_limit_runs(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = fake_module(monkeypatch, MODULES["predict-llm"], 0)
    assert cli.main(shlex.split("predict-llm --out x --mode live --max-calls 5")) == 0
    assert calls[0].max_calls == 5


@pytest.mark.parametrize("command", ["fetch", "train", "ask-eval"])
def test_a_module_that_is_not_there_yet_exits_two(
    command: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # None in sys.modules makes the import fail whether or not the module exists.
    monkeypatch.setitem(sys.modules, MODULES[command], None)
    line = next(line for line in DOCUMENTED if line.split()[0] == command)
    assert cli.main(shlex.split(line)) == 2
    assert f"filing-nlp {command}: not available yet" in capsys.readouterr().err


def test_a_module_without_run_is_not_available(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setitem(sys.modules, MODULES["cost"], types.ModuleType(MODULES["cost"]))
    assert cli.main(["cost"]) == 2
    assert "not available yet" in capsys.readouterr().err


def test_a_missing_dependency_is_not_reported_as_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def broken(name: str) -> types.ModuleType:
        raise ModuleNotFoundError("No module named 'somelib'", name="somelib")

    monkeypatch.setattr(cli.importlib, "import_module", broken)
    with pytest.raises(ModuleNotFoundError, match="somelib"):
        cli.main(["cost"])


def test_help_does_not_load_the_heavy_libraries() -> None:
    code = (
        "import sys\n"
        "from filing_nlp.cli import main\n"
        "try:\n"
        "    main(['--help'])\n"
        "except SystemExit:\n"
        "    pass\n"
        "print(sorted({'torch', 'transformers', 'polars', 'sklearn'} & set(sys.modules)))\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert result.stdout.strip().splitlines()[-1] == "[]"


def test_help_exits_zero_and_lists_every_command(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exit_info:
        cli.main(["--help"])
    assert exit_info.value.code == 0
    text = capsys.readouterr().out
    assert "usage: filing-nlp" in text
    assert all(command in text for command in MODULES)


def test_no_command_is_wrong_usage(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main([]) == 2
    assert "usage: filing-nlp" in capsys.readouterr().err


def test_console_script_is_installed() -> None:
    script = shutil.which("filing-nlp")
    assert script is not None
    result = subprocess.run([script, "--help"], capture_output=True, text=True, check=False)
    assert result.returncode == 0
    assert "usage: filing-nlp" in result.stdout
