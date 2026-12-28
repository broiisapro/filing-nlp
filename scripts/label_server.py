"""Serve one local model file to `predict-llm --task guidance`, on this machine only.

    python scripts/label_server.py MODEL.gguf NAME [PORT]

It is a tidied copy of the script that made the silver labels with the model described in
`configs/silver-models.yaml`, and gave the same label for 20 of 20 releases. It needs
`llama-cpp-python`, which the project itself does not use, so run it from an environment of its
own. Then set `LLM_BASE_URL=http://127.0.0.1:PORT/v1`, `LLM_MODEL=NAME` and any `LLM_API_KEY`.

The model does not write freely. Each of the five labels is put into the reply, and the one the
model finds most likely is the answer. So every reply can be read, also when the model is unsure.
Thinking is off, and every request starts from an empty memory.
"""

import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import numpy as np
from jinja2.sandbox import ImmutableSandboxedEnvironment

LABELS = ("raised", "lowered", "maintained", "initiated", "none")
CONTEXT = 12288  # tokens; the longest prompt has about half as many
ONE_AT_A_TIME = threading.Lock()


def replies() -> dict[str, str]:
    return {label: json.dumps({"label": label}) for label in LABELS}


def shared_start(rows: list[list[int]]) -> int:
    """How many tokens all rows have in common at the start, always leaving one in each."""
    size = min(map(len, rows)) - 1
    while len({tuple(row[:size]) for row in rows}) > 1:
        size -= 1
    return size


def log_shares(scores: np.ndarray) -> np.ndarray:
    scores = scores.astype(np.float64)
    top = scores.max()
    return scores - top - np.log(np.exp(scores - top).sum())


class LocalModel:
    def __init__(self, path: str) -> None:
        from llama_cpp import Llama

        self.llm: Any = Llama(
            path, n_gpu_layers=-1, n_ctx=CONTEXT, n_batch=1024, n_ubatch=1024, seed=0, verbose=False
        )
        environment = ImmutableSandboxedEnvironment(
            trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"]
        )
        self.template = environment.from_string(self.llm.metadata["tokenizer.chat_template"])

    def _next(self) -> np.ndarray:
        found = self.llm._ctx.get_logits_ith(-1)
        return log_shares(np.ctypeslib.as_array(found, shape=(self.llm.n_vocab(),)).copy())

    def answer(self, messages: list[dict[str, str]]) -> tuple[str, int, int]:
        """The reply, and how many tokens were read and written."""
        text = self.template.render(
            messages=messages, add_generation_prompt=True, enable_thinking=False
        )
        rows = {
            label: self.llm.tokenize((text + reply).encode(), add_bos=False, special=True)
            for label, reply in replies().items()
        }
        start = shared_start(list(rows.values()))
        self.llm.reset()
        self.llm._ctx.kv_cache_clear()
        self.llm.eval(rows[LABELS[0]][:start])
        first, state = self._next(), self.llm.save_state()
        scores = {}
        for label, row in rows.items():
            score = first[row[start]]
            for token, following in zip(row[start:], row[start + 1 :], strict=False):
                self.llm.eval([token])
                score += self._next()[following]
            scores[label] = float(score)
            self.llm.load_state(state)
        best = max(scores, key=lambda label: scores[label])
        return replies()[best], start, len(rows[best]) - start


def handler(model: LocalModel, name: str) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if body.get("model") != name or not self.path.endswith("/chat/completions"):
                self.send(404, {"error": f"only {name} is served here"})
                return
            with ONE_AT_A_TIME:
                reply, read, written = model.answer(body["messages"])
            message = {"role": "assistant", "content": reply}
            usage = {"prompt_tokens": read, "completion_tokens": written}
            self.send(200, {"model": name, "choices": [{"message": message}], "usage": usage})

        def send(self, status: int, content: dict[str, Any]) -> None:
            data = json.dumps(content).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    return Handler


if __name__ == "__main__":
    if len(sys.argv) not in (3, 4):
        sys.exit(__doc__)
    port = int(sys.argv[3]) if len(sys.argv) == 4 else 8912
    served = handler(LocalModel(sys.argv[1]), sys.argv[2])
    ThreadingHTTPServer(("127.0.0.1", port), served).serve_forever()
