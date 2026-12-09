#!/usr/bin/env python3
"""Local mock LLM provider for offline benchmarks.

Serves the three API shapes used by the benchmarked CLIs on 127.0.0.1:
  - Anthropic Messages API  POST /v1/messages          (Claude Code, pi)
  - OpenAI Chat Completions POST /v1/chat/completions  (pi, opencode)
  - OpenAI Responses API    POST /v1/responses         (Codex)

Every request gets the same canned reply ("DONE") so no provider round
trip leaves the machine and nothing is spent. Supports SSE streaming for
all three shapes because several clients stream unconditionally.

Usage: python3 stub_server.py --port-file <path> [--reply TEXT]
The chosen port is written to <path> so the harness can pick it up.
"""

import argparse
import json
import os
import time
from urllib.parse import urlsplit
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

REPLY = "DONE"


def sse(events):
    out = []
    for event, data in events:
        out.append(f"event: {event}\ndata: {json.dumps(data)}\n\n")
    out.append("data: [DONE]\n\n")
    return "".join(out).encode()


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    def _log(self, req):
        path = os.environ.get("STUB_LOG")
        if path:
            with open(path, "a") as f:
                f.write(f"{self.command} {self.path} {json.dumps(req)[:200000]}\n")

    def _send(self, code, body, content_type="application/json"):
        if isinstance(body, str):
            body = body.encode()
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read(self):
        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(length) if length else b""
        try:
            return json.loads(raw)
        except Exception:
            return {}

    def do_GET(self):
        path = urlsplit(self.path).path
        if path.startswith("/v1/models"):
            self._send(200, json.dumps({"object": "list", "data": [
                {"id": "stub-model", "object": "model"},
                {"id": "claude-haiku-4-5", "object": "model"},
                {"id": "gpt-5-codex", "object": "model"},
            ]}))
        else:
            self._send(404, '{"error":"not found"}')

    def do_POST(self):
        req = self._read()
        self._log(req)
        stream = bool(req.get("stream"))
        path = urlsplit(self.path).path
        if path.endswith("/v1/messages"):
            self._anthropic(req, stream)
        elif path.endswith("/v1/chat/completions"):
            self._chat(req, stream)
        elif path.endswith("/v1/responses"):
            self._responses(req, stream)
        else:
            self._send(404, '{"error":"not found"}')

    # Anthropic Messages -------------------------------------------------
    def _anthropic(self, req, stream):
        model = req.get("model", "claude-haiku-4-5")
        if not stream:
            self._send(200, json.dumps({
                "id": "msg_stub",
                "type": "message",
                "role": "assistant",
                "model": model,
                "content": [{"type": "text", "text": REPLY}],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 10, "output_tokens": 2},
            }))
            return
        events = [
            ("message_start", {"type": "message_start",
                               "message": {"id": "msg_stub", "type": "message",
                                           "role": "assistant", "model": model,
                                           "content": [], "stop_reason": None,
                                           "usage": {"input_tokens": 10,
                                                     "output_tokens": 0}}}),
            ("content_block_start", {"type": "content_block_start",
                                     "index": 0,
                                     "content_block": {"type": "text", "text": ""}}),
            ("content_block_delta", {"type": "content_block_delta", "index": 0,
                                     "delta": {"type": "text_delta",
                                               "text": REPLY}}),
            ("content_block_stop", {"type": "content_block_stop", "index": 0}),
            ("message_delta", {"type": "message_delta",
                               "delta": {"stop_reason": "end_turn"},
                               "usage": {"output_tokens": 2}}),
            ("message_stop", {"type": "message_stop"}),
        ]
        self._send(200, sse(events), "text/event-stream")

    # OpenAI Chat Completions --------------------------------------------
    def _chat(self, req, stream):
        model = req.get("model", "stub-model")
        if not stream:
            self._send(200, json.dumps({
                "id": "chatcmpl_stub",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": model,
                "choices": [{"index": 0,
                             "message": {"role": "assistant", "content": REPLY},
                             "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 2,
                          "total_tokens": 12},
            }))
            return
        base = {"id": "chatcmpl_stub", "object": "chat.completion.chunk",
                "created": int(time.time()), "model": model}
        chunks = [
            dict(base, choices=[{"index": 0, "delta": {"role": "assistant"},
                                 "finish_reason": None}]),
            dict(base, choices=[{"index": 0,
                                 "delta": {"content": REPLY},
                                 "finish_reason": None}]),
            dict(base, choices=[{"index": 0, "delta": {},
                                 "finish_reason": "stop"}]),
        ]
        events = [("message", c) for c in chunks]
        self._send(200, sse(events), "text/event-stream")

    # OpenAI Responses -----------------------------------------------------
    def _responses(self, req, stream):
        model = req.get("model", "gpt-5-codex")
        body = {
            "id": "resp_stub",
            "object": "response",
            "created_at": int(time.time()),
            "status": "completed",
            "model": model,
            "output": [{
                "type": "message",
                "id": "msg_stub",
                "status": "completed",
                "role": "assistant",
                "content": [{"type": "output_text", "text": REPLY,
                             "annotations": []}],
            }],
            "usage": {"input_tokens": 10, "output_tokens": 2,
                      "total_tokens": 12},
        }
        if not stream:
            self._send(200, json.dumps(body))
            return
        events = [
            ("response.created", {"type": "response.created",
                                  "response": dict(body, status="in_progress")}),
            ("response.completed", {"type": "response.completed",
                                    "response": body}),
        ]
        self._send(200, sse(events), "text/event-stream")


def main():
    global REPLY
    ap = argparse.ArgumentParser()
    ap.add_argument("--port-file", required=True)
    global REPLY
    ap.add_argument("--reply", default=REPLY)
    args = ap.parse_args()
    REPLY = args.reply
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    with open(args.port_file, "w") as f:
        f.write(str(server.server_address[1]))
    server.serve_forever()


if __name__ == "__main__":
    main()
