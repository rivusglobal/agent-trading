"""A fake local endpoint that speaks the OpenAI chat format. It makes no paid call.

Used by the tests and the rehearsal. Every answer is made up: a number from a hash of the model
and the prompt, so it changes as the prices do, then a made-up reason on the second line.
"""

from __future__ import annotations

import hashlib
import json
import threading
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import TracebackType
from typing import Any

Answer = Callable[[str, str, int], tuple[int, bytes]]


def made_up_reply(model: str, prompt: str, content: str | None = None) -> bytes:
    digest = hashlib.sha256(f"{model}|{prompt}".encode()).digest()
    text = f"{digest[0] % 9 / 8:g}\nMade up: a hash of the prompt." if content is None else content
    tokens_in = len(prompt) // 4
    return json.dumps(
        {
            "id": "fake-completion",
            "model": model,
            "provider": "FakeProvider",
            "choices": [
                {"message": {"role": "assistant", "content": text}, "finish_reason": "stop"}
            ],
            "usage": {
                "prompt_tokens": tokens_in,
                "completion_tokens": 3,
                "cost": round(tokens_in * 1e-7, 8),
            },
        }
    ).encode()


def default_answer(model: str, prompt: str, call_number: int) -> tuple[int, bytes]:
    return 200, made_up_reply(model, prompt)


class FakeEndpoint:
    def __init__(self, answer: Answer = default_answer) -> None:
        self.answer = answer
        self.calls: list[tuple[str, str]] = []
        self._server: ThreadingHTTPServer | None = None

    @property
    def url(self) -> str:
        assert self._server is not None
        return f"http://127.0.0.1:{self._server.server_address[1]}/v1"

    def __enter__(self) -> FakeEndpoint:
        endpoint = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                request: dict[str, Any] = json.loads(
                    self.rfile.read(int(self.headers["Content-Length"]))
                )
                model, prompt = request["model"], request["messages"][0]["content"]
                endpoint.calls.append((model, prompt))
                status, body = endpoint.answer(model, prompt, len(endpoint.calls))
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, format: str, *args: object) -> None:
                return None

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self._server.serve_forever, daemon=True).start()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        assert self._server is not None
        self._server.shutdown()
        self._server.server_close()
