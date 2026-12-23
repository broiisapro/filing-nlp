"""The HTTP API: what it accepts, what it answers and what it never does."""

import argparse
import asyncio
import json
import socket
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import uvicorn
from fastapi.testclient import TestClient

from filing_nlp import cli, schemas
from filing_nlp.corpus.clean import clean_html, clean_text, decode_html
from filing_nlp.interfaces import StubPredictor
from filing_nlp.models import finetune
from filing_nlp.serve import api
from filing_nlp.serve.classify import MAX_ITEMS, MAX_TEXT_CHARS, Classifier, open_classifier
from filing_nlp.serve.filings import FilingStore

FIXTURES = Path(__file__).parent / "fixtures" / "sec"
REQUEST_FILE = Path(__file__).parent / "fixtures" / "classify_request.json"
TINY_MODEL = Path(__file__).parent / "fixtures" / "tiny_model"

APPLE = "0000320193-25-000007"
EXHIBITS_ONLY = "0001387131-19-004984"
EXHIBITS_ONLY_TEXT = (
    "Item 9.01 Financial Statements and Exhibits.\n(d) Exhibits\n99.1 Press release"
)


@pytest.fixture(autouse=True)
def no_user_agent(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SEC_USER_AGENT", raising=False)


class Recorder(StubPredictor):
    """The stub, remembering what it was given."""

    def __init__(self) -> None:
        super().__init__()
        self.batches: list[list[str]] = []

    def predict(self, texts: list[str]) -> list[dict[str, float]]:
        self.batches.append(texts)
        return super().predict(texts)


def client_for(predictor: StubPredictor | None = None, **options: Any) -> TestClient:
    classifier = Classifier(predictor or StubPredictor(), FilingStore(FIXTURES), **options)
    return TestClient(api.create_app(classifier), raise_server_exceptions=False)


@pytest.fixture
def client() -> Iterator[TestClient]:
    with client_for() as client:
        yield client


def post_raw(client: TestClient, body: bytes) -> Any:
    return client.post("/classify", content=body, headers={"content-type": "application/json"})


def test_health(client: TestClient) -> None:
    answer = client.get("/health")

    assert answer.status_code == 200
    assert answer.json() == {"status": "ok"}


def test_model(client: TestClient) -> None:
    assert client.get("/model").json() == {
        "version": "stub",
        "labels": schemas.label_keys(),
        "thresholds": dict.fromkeys(schemas.label_keys(), 0.5),
    }


def test_one_text_is_cleaned_like_the_corpus_and_classified() -> None:
    text = "Item 8.01 Other Events.\nThe board declared a dividend of $1.00 a share."
    recorder = Recorder()

    answer = client_for(recorder).post("/classify", json={"texts": [text]})

    assert answer.status_code == 200
    cleaned = clean_text(text)
    assert cleaned == "The board declared a dividend of $1.00 a share."
    assert recorder.batches == [[cleaned]]
    [result] = answer.json()["results"]
    assert answer.json()["model_version"] == "stub"
    assert result["accession"] is None
    assert result["text"] == cleaned
    assert list(result["probabilities"]) == schemas.label_keys()
    assert result["probabilities"]["item_2_02"] == 0.9
    assert result["labels"] == ["item_2_02"]


def test_a_label_exactly_at_its_threshold_is_given() -> None:
    stub = StubPredictor()
    stub.thresholds = dict.fromkeys(stub.labels, 0.1) | {"item_2_02": 0.91}

    answer = client_for(stub).post("/classify", json={"texts": ["Sales rose."]})

    [result] = answer.json()["results"]
    assert result["labels"] == [key for key in schemas.label_keys() if key != "item_2_02"]


def test_32_texts_are_answered_in_order(client: TestClient) -> None:
    texts = [f"Sales rose {n} percent." for n in range(MAX_ITEMS)]

    answer = client.post("/classify", json={"texts": texts})

    assert answer.status_code == 200
    assert [result["text"] for result in answer.json()["results"]] == texts


@pytest.mark.parametrize("kind", ["texts", "accessions"])
@pytest.mark.parametrize("count", [0, MAX_ITEMS + 1])
def test_no_items_and_too_many_items_are_refused(client: TestClient, kind: str, count: int) -> None:
    item = "Sales rose." if kind == "texts" else APPLE

    answer = client.post("/classify", json={kind: [item] * count})

    assert answer.status_code == 422
    assert "1 to 32" in answer.json()["detail"]


def test_a_lower_cap_on_items_can_be_set() -> None:
    client = client_for(max_items=2)

    assert client.post("/classify", json={"texts": ["a", "b"]}).status_code == 200
    answer = client.post("/classify", json={"texts": ["a", "b", "c"]})
    assert answer.status_code == 422
    assert "1 to 2" in answer.json()["detail"]


@pytest.mark.parametrize(
    "body",
    [
        {"texts": ["a"], "accessions": [APPLE]},
        {"texts": [], "accessions": [APPLE]},
        {},
        {"texts": None, "accessions": None},
        {"texts": "Sales rose."},
        {"texts": [1]},
        {"texts": [None]},
        {"text": ["a"]},
        {"texts": ["a"], "extra": 1},
        ["a"],
    ],
)
def test_a_request_of_the_wrong_shape_is_refused(client: TestClient, body: object) -> None:
    answer = client.post("/classify", json=body)

    assert answer.status_code == 422
    assert isinstance(answer.json()["detail"], str)


@pytest.mark.parametrize(
    "body",
    [
        b"",
        b"not json",
        b'{"texts": ["a"]',
        b'{"texts": ["\xff"]}',
        b'{"texts": ["\\ud800"]}',
        b'{"\\ud800": 1}',
        b'{"accessions": ["\\ud800"]}',
        b"[" * 100_000,
    ],
)
def test_a_broken_body_is_refused_not_a_crash(client: TestClient, body: bytes) -> None:
    answer = post_raw(client, body)

    assert answer.status_code in (400, 422)
    assert "detail" in answer.json()


@pytest.mark.parametrize(
    ("body", "detail"),
    [
        (b"not json", "JSON decode error"),
        (b"{}", "send either texts or accessions, not both"),
        (b'{"texts": ["a", 1]}', "texts.1: Input should be a valid string"),
    ],
)
def test_an_error_says_what_is_wrong(client: TestClient, body: bytes, detail: str) -> None:
    assert post_raw(client, body).json() == {"detail": detail}


def test_an_error_does_not_repeat_what_was_sent(client: TestClient) -> None:
    answer = client.post("/classify", json={"texts": [{"x": "y" * 10_000}]})

    assert answer.status_code == 422
    assert len(answer.content) < 500


def test_a_long_text_is_too_large(client: TestClient) -> None:
    longest = "a " * (MAX_TEXT_CHARS // 2)
    assert client.post("/classify", json={"texts": [longest]}).status_code == 200

    answer = client.post("/classify", json={"texts": ["ok", longest + "a"]})

    assert answer.status_code == 413
    assert "texts.1" in answer.json()["detail"]
    assert len(answer.content) < 500


def test_a_huge_body_is_too_large(client: TestClient) -> None:
    body = json.dumps({"texts": ["a" * api.MAX_BODY_BYTES]}).encode()

    assert post_raw(client, body).status_code == 413


def test_a_body_at_the_limit_is_read(client: TestClient) -> None:
    body = b'{"texts": ["a"]}'
    body += b" " * (api.MAX_BODY_BYTES - len(body))

    assert post_raw(client, body).status_code == 200
    assert post_raw(client, body + b" ").status_code == 413


@pytest.mark.parametrize("declared", [None, str(10**12)])
def test_a_body_is_not_read_beyond_the_limit(declared: str | None) -> None:
    """A sender that never stops, with and without saying how much it will send."""
    received = 0
    sent: list[dict[str, Any]] = []

    async def receive() -> dict[str, Any]:
        nonlocal received
        received += 1
        assert received < 100, "the body was read without end"
        return {"type": "http.request", "body": b" " * 65536, "more_body": True}

    async def send(message: dict[str, Any]) -> None:
        sent.append(message)

    headers = [(b"content-type", b"application/json")]
    if declared:
        headers.append((b"content-length", declared.encode()))
    scope = {
        "type": "http",
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": "/classify",
        "raw_path": b"/classify",
        "root_path": "",
        "query_string": b"",
        "headers": headers,
        "client": ("127.0.0.1", 1),
        "server": ("127.0.0.1", 8080),
    }
    app = api.create_app(Classifier(StubPredictor(), FilingStore(FIXTURES)))

    asyncio.run(app(scope, receive, send))

    assert sent[0]["status"] == 413
    assert received <= (0 if declared else api.MAX_BODY_BYTES // 65536 + 1)


def test_nothing_left_after_cleaning_means_no_answer_from_the_model() -> None:
    assert clean_text(EXHIBITS_ONLY_TEXT) == ""
    recorder = Recorder()
    texts = [EXHIBITS_ONLY_TEXT, "Sales rose.", "", "   "]

    answer = client_for(recorder).post("/classify", json={"texts": texts})

    assert answer.status_code == 200
    empty = {"accession": None, "probabilities": None, "labels": [], "text": ""}
    results = answer.json()["results"]
    assert [results[0], results[2], results[3]] == [empty] * 3
    assert results[1]["labels"] == ["item_2_02"]
    assert recorder.batches == [["Sales rose."]]


def test_the_model_is_not_called_when_nothing_is_left() -> None:
    recorder = Recorder()

    answer = client_for(recorder).post("/classify", json={"texts": [EXHIBITS_ONLY_TEXT]})

    assert answer.status_code == 200
    assert recorder.batches == []


def test_accessions_are_read_and_cleaned_like_the_corpus(client: TestClient) -> None:
    [html] = FilingStore(FIXTURES).documents([APPLE])
    expected = clean_html(decode_html(html))

    answer = client.post("/classify", json={"accessions": [APPLE, EXHIBITS_ONLY]})

    assert answer.status_code == 200
    first, second = answer.json()["results"]
    assert expected
    assert (first["accession"], first["text"]) == (APPLE, expected)
    assert first["labels"] == ["item_2_02"]
    assert second == {
        "accession": EXHIBITS_ONLY,
        "probabilities": None,
        "labels": [],
        "text": "",
    }


@pytest.mark.parametrize("accession", ["../../etc/passwd", "0000320193-25-00007", APPLE + "\n"])
def test_a_bad_accession_number_is_refused(client: TestClient, accession: str) -> None:
    answer = client.post("/classify", json={"accessions": [accession]})

    assert answer.status_code == 422
    assert "accessions.0" in answer.json()["detail"]


def test_a_filing_that_cannot_be_had_says_why_without_paths(client: TestClient) -> None:
    answer = client.post("/classify", json={"accessions": ["0000320193-25-999999"]})

    assert answer.status_code == 503
    assert "SEC_USER_AGENT" in answer.json()["detail"]
    assert str(Path(__file__).parents[1]) not in answer.text


def test_an_unexpected_error_tells_the_client_nothing_about_the_machine() -> None:
    class Broken(StubPredictor):
        def predict(self, texts: list[str]) -> list[dict[str, float]]:
            raise RuntimeError("cannot read /Users/someone/model/model.safetensors")

    answer = client_for(Broken()).post("/classify", json={"texts": ["Sales rose."]})

    assert answer.status_code == 500
    assert answer.json() == {"detail": "the server could not answer this request"}


def test_the_example_request_works(client: TestClient) -> None:
    answer = post_raw(client, REQUEST_FILE.read_bytes())

    assert answer.status_code == 200
    results = answer.json()["results"]
    assert len(results) == 2
    assert all(result["text"] and result["probabilities"] for result in results)
    assert not any("Item" in result["text"] for result in results)


def test_the_logic_can_be_used_without_a_server() -> None:
    code = (
        "import sys\n"
        "from filing_nlp.serve.classify import open_classifier\n"
        "[result] = open_classifier('stub').classify_texts(['Sales rose.'])\n"
        "print(result.labels, sorted({'fastapi', 'uvicorn', 'torch'} & set(sys.modules)))\n"
    )

    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)

    assert done.stdout.strip() == "['item_2_02'] []"


@pytest.fixture
def served(monkeypatch: pytest.MonkeyPatch) -> list[tuple[Any, dict[str, Any]]]:
    """Stands in for the server, and records what would have been served."""
    calls: list[tuple[Any, dict[str, Any]]] = []
    monkeypatch.setattr(uvicorn, "run", lambda app, **options: calls.append((app, options)))
    return calls


def test_the_command_serves_on_the_host_and_port_asked_for(
    served: list[tuple[Any, dict[str, Any]]], capsys: pytest.CaptureFixture[str]
) -> None:
    args = ["serve", "--model", "stub", "--port", "8099", "--data", str(FIXTURES), "--limit", "2"]

    assert cli.main(args) == 0

    [(app, options)] = served
    assert (options["host"], options["port"]) == ("127.0.0.1", 8099)
    assert "SEC_USER_AGENT" in capsys.readouterr().err
    client = TestClient(app)
    assert client.post("/classify", json={"accessions": [APPLE]}).status_code == 200
    assert client.post("/classify", json={"texts": ["a", "b", "c"]}).status_code == 422


def test_a_saved_model_is_loaded_once_and_served(
    served: list[tuple[Any, dict[str, Any]]],
    corpus_path: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    folder = tmp_path / "model"
    config = finetune.TrainConfig(
        base_model=str(TINY_MODEL),
        corpus=str(corpus_path),
        out=str(folder),
        device="cpu",
        max_steps=2,
    )
    finetune.train(config, schemas.read_corpus(corpus_path), "0" * 64, folder)

    assert cli.main(["serve", "--model", str(folder), "--device", "cpu"]) == 0

    [(app, _)] = served
    monkeypatch.setattr(
        "filing_nlp.models.predict.load_predictor", lambda *_: pytest.fail("loaded again")
    )
    client = TestClient(app)
    model = client.get("/model").json()
    assert model["version"].startswith("ft-")
    for _ in range(2):
        answer = client.post("/classify", json={"texts": ["Sales rose.", "A director resigned."]})
        assert answer.status_code == 200
        assert answer.json()["model_version"] == model["version"]
        for result in answer.json()["results"]:
            assert list(result["probabilities"]) == model["labels"]


@pytest.mark.parametrize("weights", [None, b"not weights"])
def test_only_sound_safetensors_weights_are_loaded(
    served: list[tuple[Any, dict[str, Any]]],
    corpus_path: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    weights: bytes | None,
) -> None:
    folder = tmp_path / "model"
    config = finetune.TrainConfig(
        base_model=str(TINY_MODEL),
        corpus=str(corpus_path),
        out=str(folder),
        device="cpu",
        max_steps=2,
    )
    finetune.train(config, schemas.read_corpus(corpus_path), "0" * 64, folder)
    (folder / "model.safetensors").rename(folder / "pytorch_model.bin")
    if weights is not None:
        (folder / "model.safetensors").write_bytes(weights)

    assert cli.main(["serve", "--model", str(folder)]) == 1

    assert served == []
    assert "safetensors" in capsys.readouterr().err.lower()


def test_a_model_that_is_not_there_is_an_error_not_a_crash(
    served: list[tuple[Any, dict[str, Any]]], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli.main(["serve", "--model", str(tmp_path / "no-model")]) == 1

    assert served == []
    assert "no-model" in capsys.readouterr().err


def test_a_port_in_use_is_an_error_not_a_crash() -> None:
    with socket.socket() as taken:
        taken.bind(("127.0.0.1", 0))
        taken.listen()
        args = argparse.Namespace(
            model="stub",
            host="127.0.0.1",
            port=taken.getsockname()[1],
            data=None,
            device=None,
            seed=None,
            limit=None,
        )

        assert api.run(args) == 1


def test_the_data_folder_defaults_to_the_one_fetch_writes() -> None:
    classifier = open_classifier("stub")

    assert classifier.data == Path("data")


class CountingPredictor(StubPredictor):
    """Records how many texts it is given at a time, and answers with each text's number."""

    def __init__(self, version: str) -> None:
        super().__init__()
        self.version = version
        self.given: list[int] = []

    def predict(self, texts: list[str]) -> list[dict[str, float]]:
        self.given.append(len(texts))
        return [dict.fromkeys(self.labels, int(text.split()[-1]) / 100) for text in texts]


@pytest.mark.parametrize(
    ("version", "groups"), [("ft-onnx-0123456789ab", [8, 8, 4]), ("ft-0123456789ab", [20])]
)
def test_an_int8_model_gets_a_request_in_groups(
    version: str, groups: list[int], tmp_path: Path
) -> None:
    """Its memory grows steeply with the number of filings it holds at once."""
    predictor = CountingPredictor(version)
    classifier = Classifier(predictor, FilingStore(tmp_path))

    results = classifier.classify_texts([f"Filing {number}" for number in range(20)])

    assert predictor.given == groups
    for number, result in enumerate(results):
        assert result.probabilities == dict.fromkeys(predictor.labels, number / 100)
