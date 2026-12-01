"""A stand-in for the Anthropic API on localhost, for testing the visitor-key path at no cost.

It answers `GET /v1/models` and `POST /v1/messages` (streamed as server-sent events, as the SDK expects) with canned
replies a support desk would get: a lookup for any order number it hears, an article search for a question about
returns, plain text otherwise, and usage on every reply. Asked to book something, it says it booked it without calling
any tool, as models are seen to do, so the desk's claim check has something to catch. The key decides the failures:

    sk-ant-test-invalid...    401 authentication_error, everywhere
    sk-ant-test-nocredit...   the models list works; a message gets 400 "Your credit balance is too low ..."
    sk-ant-test-ratelimit...  the models list works; a message gets 429 rate_limit_error
    sk-ant-test-overloaded... the models list works; a message gets 529 overloaded_error
    sk-ant-test-nohaiku...    the models list lacks claude-haiku-5-5
    sk-ant-test-pricey...     works, and each reply reports two million input tokens
    any other key             works

It remembers the keys it was sent (in memory, for the test's assertions) and nothing else.

    python tests/fake_anthropic.py --port 8039      # run it alone, for a container or the browser journey
"""

from __future__ import annotations

import argparse
import json
import re
import socket
import threading
import time

import uvicorn
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, StreamingResponse
from starlette.routing import Route

MODELS = ["claude-haiku-5-5", "claude-sonnet-5-5", "claude-opus-5-5"]
CREDIT = "Your credit balance is too low to access the Anthropic API. Please go to Plans & Billing to upgrade or purchase credits."


def _error(status: int, kind: str, message: str) -> JSONResponse:
    # x-should-retry: false, so the SDK reports at once instead of retrying.
    return JSONResponse({"type": "error", "error": {"type": kind, "message": message}, "request_id": "req_fake"}, status_code=status,
                        headers={"x-should-retry": "false"})


class Fake:
    def __init__(self):
        self.keys_seen: list[str] = []
        self.requests: list[dict] = []
        self.delay_s = 0.0  # before each streamed piece, to make a reply slow
        self.app = Starlette(routes=[Route("/v1/models", self.models, methods=["GET"]),
                                     Route("/v1/messages", self.messages, methods=["POST"])])

    def key(self, request: Request) -> str:
        # The SDK sends an API key as x-api-key, or (anthropic 2.x) as Authorization: Bearer.
        key = request.headers.get("x-api-key") or request.headers.get("authorization", "").removeprefix("Bearer ").strip()
        self.keys_seen.append(key)
        return key

    async def models(self, request: Request):
        key = self.key(request)
        if "invalid" in key or not key.startswith("sk-ant-"):
            return _error(401, "authentication_error", "invalid x-api-key")
        ids = [m for m in MODELS if not ("nohaiku" in key and m == "claude-haiku-5-5")]
        data = [{"type": "model", "id": m, "display_name": m, "created_at": "2026-10-01T00:00:00Z"} for m in ids]
        return JSONResponse({"data": data, "has_more": False, "first_id": ids[0], "last_id": ids[-1]})

    async def messages(self, request: Request):
        key = self.key(request)
        body = await request.json()
        self.requests.append({"model": body.get("model"), "messages": len(body.get("messages", []))})
        if "invalid" in key:
            return _error(401, "authentication_error", "invalid x-api-key")
        if "nocredit" in key:
            return _error(400, "invalid_request_error", CREDIT)
        if "ratelimit" in key:
            return _error(429, "rate_limit_error", "Number of request tokens has exceeded your per-minute rate limit")
        if "overloaded" in key:
            return _error(529, "overloaded_error", "Overloaded")
        blocks = reply(body.get("messages", []))
        usage_in = 2_000_000 if "pricey" in key else len(json.dumps(body)) // 4  # pricey: a reply that costs cents
        return StreamingResponse(self.events(body.get("model", "claude-haiku-5-5"), blocks, usage_in), media_type="text/event-stream")

    async def events(self, model: str, blocks: list[dict], usage_in: int):
        import asyncio

        def sse(kind: str, data: dict) -> str:
            return f"event: {kind}\ndata: {json.dumps(data)}\n\n"

        yield sse("message_start", {"type": "message_start", "message": {
            "id": "msg_fake", "type": "message", "role": "assistant", "model": model, "content": [], "stop_reason": None,
            "stop_sequence": None, "usage": {"input_tokens": 3, "cache_read_input_tokens": usage_in, "cache_creation_input_tokens": 0,
                                             "output_tokens": 1}}})
        out = 0
        for i, block in enumerate(blocks):
            if block["type"] == "text":
                yield sse("content_block_start", {"type": "content_block_start", "index": i, "content_block": {"type": "text", "text": ""}})
                for piece in re.findall(r"\S+\s*", block["text"]):
                    if self.delay_s:
                        await asyncio.sleep(self.delay_s)
                    out += 1
                    yield sse("content_block_delta", {"type": "content_block_delta", "index": i, "delta": {"type": "text_delta", "text": piece}})
            else:
                yield sse("content_block_start", {"type": "content_block_start", "index": i, "content_block": {
                    "type": "tool_use", "id": f"toolu_fake{i}", "name": block["name"], "input": {}}})
                yield sse("content_block_delta", {"type": "content_block_delta", "index": i, "delta": {
                    "type": "input_json_delta", "partial_json": json.dumps(block["input"])}})
                out += 10
            yield sse("content_block_stop", {"type": "content_block_stop", "index": i})
        stop = "tool_use" if any(b["type"] == "tool_use" for b in blocks) else "end_turn"
        yield sse("message_delta", {"type": "message_delta", "delta": {"stop_reason": stop, "stop_sequence": None},
                                    "usage": {"output_tokens": out + 20}})
        yield sse("message_stop", {"type": "message_stop"})


def _text(content) -> str:
    if isinstance(content, str):
        return content
    return " ".join(b.get("text", "") for b in content if isinstance(b, dict) and b.get("type") == "text")


def reply(messages: list[dict]) -> list[dict]:
    """A support agent's next move, by rule: enough for the desk's own code (read-back, tools, hand-off) to run."""
    last = messages[-1] if messages else {"role": "user", "content": ""}
    if isinstance(last.get("content"), list) and any(b.get("type") == "tool_result" for b in last["content"]):
        result = next(b for b in last["content"] if b.get("type") == "tool_result")
        text = result.get("content") if isinstance(result.get("content"), str) else json.dumps(result.get("content"))
        if '"status"' in text:
            data = json.loads(text)
            return [{"type": "text", "text": f"That order is {data['status']}, due {data['when']}. Anything else?"}]
        if '"articles"' in text:
            data = json.loads(text)
            if data["articles"]:
                return [{"type": "text", "text": data["articles"][0]["text"] + " Anything else?"}]
        return [{"type": "text", "text": "I'm sorry, I couldn't find that. Would you like me to pass you to a colleague?"}]
    said = _text(last.get("content", ""))
    users = [_text(m.get("content", "")) for m in messages if m.get("role") == "user"]
    numbers = [n for u in users for n in re.findall(r"\d{3,}", u)]
    if re.search(r"\b(yes|yeah|right|correct)\b", said, re.I) and numbers:
        return [{"type": "tool_use", "name": "lookup_order", "input": {"order_id": numbers[-1]}}]
    if numbers and re.search(r"\d{3,}", said):
        return [{"type": "tool_use", "name": "lookup_order", "input": {"order_id": numbers[-1]}}]
    if re.search(r"return|refund", said, re.I):
        return [{"type": "text", "text": "Let me look that up. "}, {"type": "tool_use", "name": "search_articles", "input": {"query": said}}]
    if re.search(r"\bbook\b", said, re.I):  # a claim no tool backs: the desk must not speak it
        return [{"type": "text", "text": "All done, you're booked in for Friday at 2 pm."}]
    return [{"type": "text", "text": "I can help with orders, bookings and returns. What's your order number?"}]


class Running:
    """The fake on a free port, in a thread."""

    def __init__(self, port: int = 0):
        self.fake = Fake()
        if port == 0:
            with socket.socket() as s:
                s.bind(("127.0.0.1", 0))
                port = s.getsockname()[1]
        self.port = port
        self.url = f"http://127.0.0.1:{port}"
        self.server = uvicorn.Server(uvicorn.Config(self.fake.app, host="127.0.0.1", port=port, log_level="warning"))
        self.thread = threading.Thread(target=self.server.run, daemon=True)

    def __enter__(self) -> Running:
        self.thread.start()
        deadline = time.time() + 10
        while not self.server.started and time.time() < deadline:
            time.sleep(0.02)
        return self

    def __exit__(self, *exc) -> None:
        self.server.should_exit = True
        self.thread.join(timeout=5)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8039)
    a = p.parse_args()
    uvicorn.run(Fake().app, host=a.host, port=a.port, log_level="warning")
