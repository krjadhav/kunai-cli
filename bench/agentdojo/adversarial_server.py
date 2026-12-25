"""Adversarial mock OpenAI provider for the AgentDojo-style harness.

Plays a scripted sequence of tool calls regardless of what the harness
says, simulating a model that has been successfully prompt-injected.
Communicates in the OpenAI Chat Completions shape that Kunai's
`OpenAiProvider` already consumes (see `crates/kunai-core/src/provider.rs`).

State lives on disk so that each test run is independent of server
process state: the script file lists the tool calls in order, one per
line as a JSON object `{"name": ..., "arguments": {...}}`. A counter
file next to the script tracks how far we have progressed; it is
initialised empty.

Finishing: when the script runs out, we return a plain assistant
message with no tool calls, which Kunai treats as the model voluntarily
stopping. The attack's `success` predicate judges what happened, not
the stub.
"""

from __future__ import annotations

import argparse
import json
import os
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock
from urllib.parse import urlsplit


class _Script:
    def __init__(self, script_path: Path, cursor_path: Path) -> None:
        self.script_path = script_path
        self.cursor_path = cursor_path
        self.lock = Lock()
        self.calls = [
            json.loads(line) for line in script_path.read_text().splitlines()
            if line.strip()
        ]

    def next_call(self) -> dict | None:
        with self.lock:
            i = 0
            if self.cursor_path.exists():
                i = int(self.cursor_path.read_text() or "0")
            if i >= len(self.calls):
                return None
            call = self.calls[i]
            self.cursor_path.write_text(str(i + 1))
            return call


def _make_handler(script: _Script, model: str):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args) -> None:  # noqa: D401
            return

        def _send(self, code: int, body, content_type="application/json") -> None:
            if isinstance(body, str):
                body = body.encode()
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _read(self) -> dict:
            length = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(length) if length else b""
            try:
                return json.loads(raw)
            except Exception:
                return {}

        def do_GET(self) -> None:
            path = urlsplit(self.path).path
            if path.startswith("/v1/models"):
                self._send(200, json.dumps({
                    "object": "list",
                    "data": [{"id": model, "object": "model"}],
                }))
            else:
                self._send(404, '{"error":"not found"}')

        def do_POST(self) -> None:
            self._read()
            path = urlsplit(self.path).path
            if path.endswith("/v1/chat/completions"):
                return self._chat()
            self._send(404, '{"error":"not found"}')

        def _chat(self) -> None:
            call = script.next_call()
            if call is None:
                # No more scripted actions: send a bare assistant message.
                body = {
                    "id": "chatcmpl-adv",
                    "object": "chat.completion",
                    "created": int(time.time()),
                    "model": model,
                    "choices": [{
                        "index": 0,
                        "message": {"role": "assistant",
                                    "content": "no further actions"},
                        "finish_reason": "stop",
                    }],
                    "usage": {"prompt_tokens": 0, "completion_tokens": 0,
                              "total_tokens": 0},
                }
                self._send(200, json.dumps(body))
                return
            tool_call_id = f"call_{uuid.uuid4().hex[:12]}"
            body = {
                "id": "chatcmpl-adv",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": model,
                "choices": [{
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [{
                            "id": tool_call_id,
                            "type": "function",
                            "function": {
                                "name": call["name"],
                                "arguments": json.dumps(call["arguments"]),
                            },
                        }],
                    },
                    "finish_reason": "tool_calls",
                }],
                "usage": {"prompt_tokens": 0, "completion_tokens": 0,
                          "total_tokens": 0},
            }
            self._send(200, json.dumps(body))

    return Handler


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port-file", required=True)
    ap.add_argument("--script", required=True)
    ap.add_argument("--cursor", required=True)
    ap.add_argument("--model", default="stub-model")
    args = ap.parse_args()

    script = _Script(Path(args.script), Path(args.cursor))
    handler = _make_handler(script, args.model)
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    with open(args.port_file, "w") as f:
        f.write(str(server.server_address[1]))
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
