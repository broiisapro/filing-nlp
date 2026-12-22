"""`filing-nlp serve`: the classifier over HTTP.

POST /classify takes {"texts": [...]} or {"accessions": [...]}, and answers
{"model_version": ..., "results": [{accession, probabilities, labels, text}, ...]} in the order
asked. GET /health and GET /model say that the server is up and which model it has.
"""

import argparse
import os
import sys
from typing import Self

import uvicorn
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, StrictStr, model_validator
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from filing_nlp.serve.classify import MAX_ITEMS, Classifier, Result, open_classifier
from filing_nlp.serve.errors import BadInput, NotFound, RequestError, TooLarge, Unavailable
from filing_nlp.serve.model import ModelUnavailable

# Room for 32 texts of 30,000 characters each. Nothing longer is read.
MAX_BODY_BYTES = 1024 * 1024
_STATUS: dict[type[RequestError], int] = {
    BadInput: 422,
    TooLarge: 413,
    NotFound: 404,
    Unavailable: 503,
}


class ClassifyRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    texts: list[StrictStr] | None = None
    accessions: list[StrictStr] | None = None

    @model_validator(mode="after")
    def one_kind(self) -> Self:
        if (self.texts is None) == (self.accessions is None):
            raise ValueError("send either texts or accessions, not both")
        return self


class ClassifyResponse(BaseModel):
    model_version: str
    results: list[Result]


class ModelInfo(BaseModel):
    version: str
    labels: list[str]
    thresholds: dict[str, float]


class BodyLimit:
    """Answer 413 to a body over the limit, without holding more of it than that."""

    def __init__(self, app: ASGIApp, max_bytes: int = MAX_BODY_BYTES) -> None:
        self.app = app
        self.max_bytes = max_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        declared = dict(scope["headers"]).get(b"content-length", b"")
        if declared.isdigit() and int(declared) > self.max_bytes:
            await self._refuse(scope, receive, send)
            return
        # A sender need not say how much is coming, so what comes is counted as well.
        body = bytearray()
        more = True
        while more:
            message = await receive()
            if message["type"] != "http.request":
                return  # The caller has gone.
            body += message.get("body", b"")
            more = message.get("more_body", False)
            if len(body) > self.max_bytes:
                await self._refuse(scope, receive, send)
                return
        waiting: list[Message] = [{"type": "http.request", "body": bytes(body)}]

        async def again() -> Message:
            return waiting.pop() if waiting else await receive()

        await self.app(scope, again, send)

    async def _refuse(self, scope: Scope, receive: Receive, send: Send) -> None:
        detail = f"the request body is over {self.max_bytes} bytes"
        await JSONResponse({"detail": detail}, status_code=413)(scope, receive, send)


def _invalid(request: Request, error: Exception) -> JSONResponse:
    """Say where the request is wrong without sending any of it back."""
    assert isinstance(error, RequestValidationError)
    problems = []
    for problem in error.errors()[:5]:
        # Only our own names and positions: any other name came from the caller.
        where = ".".join(
            str(part)
            for part in problem["loc"][1:]
            if isinstance(part, int) or part in ClassifyRequest.model_fields
        )
        if problem["type"] == "json_invalid":
            where = ""  # A position among characters, which says little.
        message = problem["msg"].removeprefix("Value error, ")
        problems.append(f"{where}: {message}" if where else message)
    return JSONResponse({"detail": "; ".join(problems)}, status_code=422)


def _refused(request: Request, error: Exception) -> JSONResponse:
    assert isinstance(error, RequestError)
    return JSONResponse({"detail": str(error)}, status_code=_STATUS[type(error)])


def _failed(request: Request, error: Exception) -> JSONResponse:
    """The server's log gets the error. The caller learns nothing about this machine."""
    return JSONResponse({"detail": "the server could not answer this request"}, status_code=500)


def create_app(classifier: Classifier) -> FastAPI:
    app = FastAPI(title="filing-nlp", description="What an SEC 8-K filing is about.")
    app.add_middleware(BodyLimit)
    app.add_exception_handler(RequestValidationError, _invalid)
    app.add_exception_handler(RequestError, _refused)
    app.add_exception_handler(Exception, _failed)

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/model")
    def model() -> ModelInfo:
        return ModelInfo(
            version=classifier.version,
            labels=classifier.labels,
            thresholds=classifier.thresholds,
        )

    @app.post("/classify")
    def classify(request: ClassifyRequest) -> ClassifyResponse:
        if request.texts is not None:
            results = classifier.classify_texts(request.texts)
        else:
            assert request.accessions is not None
            results = classifier.classify_accessions(request.accessions)
        return ClassifyResponse(model_version=classifier.version, results=results)

    return app


def run(args: argparse.Namespace) -> int:
    try:
        classifier = open_classifier(
            args.model,
            data=args.data,
            device=args.device,
            max_items=min(args.limit or MAX_ITEMS, MAX_ITEMS),
        )
    except ModelUnavailable as error:
        print(f"filing-nlp serve: {error}", file=sys.stderr)
        return 1
    if not os.environ.get("SEC_USER_AGENT", "").strip():
        print(
            "SEC_USER_AGENT is not set: only saved filings can be asked for by accession number.",
            file=sys.stderr,
        )
    try:
        uvicorn.run(create_app(classifier), host=args.host, port=args.port)
    except SystemExit:
        return 1  # The server could not start, and has logged why.
    finally:
        classifier.close()
    return 0
