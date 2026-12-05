"""A stand-in for a local model server (Ollama, LM Studio, llama.cpp, vLLM) on localhost, for testing voice-desk's
`local:` agent with no model downloaded and nothing installed.

It answers `GET /v1/models` (it has `qwen3:8b`) and `POST /v1/chat/completions`, streamed as server-sent events the
way those servers stream: text in pieces, a tool call's arguments in pieces with no id (as some send), and usage only
if asked for. Its replies follow rules, like tests/fake_anthropic.py: a lookup for an order number it hears, the
status once the lookup comes back, and, asked to book something, a claim that it booked it with no tool called, so the
desk's claim check has something to catch. It remembers every request, headers included, for the tests.

    python tests/fake_openai.py --port 8038     # run it alone, then LOCAL_LLM_BASE_URL=http://127.0.0.1:8038/v1
"""

from __future__ import annotations

import argparse
import json
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

MODELS = ("qwen3:8b",)


def reply(messages: list[dict]) -> dict:
    """The next assistant message, by rule: {"content": ...} or {"tool_calls": [(name, arguments)]}."""
    last = messages[-1]
    if last["role"] == "tool":
        text = last["content"]
        if '"status"' in text:
            data = json.loads(text)
            return {"content": f"That order is {data['status']}, due {data['when']}. Anything else?"}
        return {"content": "I'm sorry, I couldn't find that. Would you like me to pass you to a colleague?"}
    said = str(last.get("content") or "")
    users = [str(m.get("content") or "") for m in messages if m["role"] == "user"]
    numbers = [n for u in users for n in re.findall(r"\d{3,}", u)]
    if numbers and (re.search(r"\d{3,}", said) or re.search(r"\b(yes|yeah|right|correct)\b", said, re.I)):
        return {"tool_calls": [("lookup_order", {"order_id": numbers[-1]})]}
    if re.search(r"\bbook\b", said, re.I):
        return {"content": "All done, you're booked in for Friday at 2 pm."}
    return {"content": "I can help with orders, bookings and returns. What's your order number?"}


def chunks(message: dict, model: str, usage: bool) -> list[dict]:
    def chunk(delta: dict | None, finish: str | None = None, used: dict | None = None) -> dict:
        choices = [] if delta is None else [{"index": 0, "delta": delta, "finish_reason": finish}]
        return {"id": "chatcmpl-fake", "object": "chat.completion.chunk", "created": 0, "model": model, "choices": choices,
                "usage": used}

    out = [chunk({"role": "assistant", "content": ""})]
    if "content" in message:
        words = re.findall(r"\S+\s*", message["content"])
        out += [chunk({"content": w}) for w in words]
        out.append(chunk({}, "stop"))
    else:
        for i, (name, args) in enumerate(message["tool_calls"]):
            text = json.dumps(args)
            half = len(text) // 2
            out.append(chunk({"tool_calls": [{"index": i, "function": {"name": name, "arguments": text[:half]}}]}))
            out.append(chunk({"tool_calls": [{"index": i, "function": {"arguments": text[half:]}}]}))
        out.append(chunk({}, "tool_calls"))
    if usage:
        out.append(chunk(None, used={"prompt_tokens": 420, "completion_tokens": 18, "total_tokens": 438}))
    return out


class Handler(BaseHTTPRequestHandler):
    server: FakeLocal

    def log_message(self, *args) -> None:
        pass

    def send(self, status: int, body: bytes, kind: str = "application/json") -> None:
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        self.server.requests.append((self.path, {k.lower(): v for k, v in self.headers.items()}, None))
        if self.path != "/v1/models":
            return self.send(404, b"404 page not found", "text/plain")
        data = [{"id": m, "object": "model", "created": 0, "owned_by": "library"} for m in MODELS]
        self.send(200, json.dumps({"object": "list", "data": data}).encode())

    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.requests.append((self.path, {k.lower(): v for k, v in self.headers.items()}, body))
        if self.path != "/v1/chat/completions":
            return self.send(404, b"404 page not found", "text/plain")
        if body["model"] not in MODELS:  # what Ollama answers for a model that is not pulled
            error = {"message": f'model "{body["model"]}" not found, try pulling it first', "type": "api_error"}
            return self.send(404, json.dumps({"error": error}).encode())
        message = reply(body["messages"])
        if not body.get("stream"):
            calls = [{"id": f"call_{i}", "type": "function", "function": {"name": n, "arguments": json.dumps(a)}}
                     for i, (n, a) in enumerate(message.get("tool_calls", []))]
            choice = {"index": 0, "message": {"role": "assistant", "content": message.get("content"),
                                              **({"tool_calls": calls} if calls else {})},
                      "finish_reason": "tool_calls" if calls else "stop"}
            return self.send(200, json.dumps({"id": "chatcmpl-fake", "object": "chat.completion", "created": 0,
                                              "model": body["model"], "choices": [choice]}).encode())
        events = chunks(message, body["model"], bool((body.get("stream_options") or {}).get("include_usage")))
        self.send(200, ("".join(f"data: {json.dumps(c)}\n\n" for c in events) + "data: [DONE]\n\n").encode(), "text/event-stream")


class FakeLocal(ThreadingHTTPServer):
    def __init__(self, port: int = 0) -> None:
        super().__init__(("127.0.0.1", port), Handler)
        self.requests: list[tuple[str, dict, dict | None]] = []

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.server_address[1]}/v1"

    def __enter__(self) -> FakeLocal:
        threading.Thread(target=self.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()
        return self

    def __exit__(self, *exc) -> None:
        self.shutdown()
        self.server_close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--port", type=int, default=8038)
    port = parser.parse_args().port
    with FakeLocal(port) as fake:
        print(f"a fake local model server at {fake.url}", flush=True)
        threading.Event().wait()
