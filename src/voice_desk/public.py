"""Public mode (PUBLIC_MODE=1): the desk on a small shared server, open to anyone with the link.

Everything public mode changes is here, and its limits are the constants of `Limits`, which the page shows:

- **No key of the server's is used.** Provider keys are removed from the environment at start. With no key a visitor
  talks to the rule-based stand-in on the real speech engines; with their own Anthropic key, Claude answers.
- **The visitor's key** is held in memory for their call only, sent only to api.anthropic.com (checked first with
  `GET /v1/models`, which costs nothing), never written, logged or returned, and dropped when the call ends. Any
  `sk-ant-` string that reaches a log line is masked (`Redactor`).
- **One call at a time.** A second caller is told the line is busy, and for how long at most.
- **A call lasts at most three minutes**, then ends with a line saying why; **10 calls an hour** from one address.
- **Nothing of a call is kept.** Its call log lives in memory for the call (the visitor's page gets the transcript)
  and is dropped when the call ends.
- **No server-side fetch of anything a visitor names.** The only outbound requests are to the Anthropic API, at an
  address the operator sets (`VOICE_DESK_ANTHROPIC_URL`, by default https://api.anthropic.com); nothing a visitor
  sends can change it, and the model must be one of `MODELS`.
"""

from __future__ import annotations

import asyncio
import io
import math
import os
import re
import time
import uuid
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

ANTHROPIC_URL = "https://api.anthropic.com"
RECORDED_URL = "https://gb369rtl.github.io/voice-desk/"
REPO = "https://github.com/gb369rtl/voice-desk"


@dataclass(frozen=True)
class Limits:
    """The limits of public mode, in one place. /api/config serves them and the page shows them."""

    max_call_s: float = 180.0  # a call ends after three minutes, with a line saying so
    concurrent_calls: int = 1  # the speech models need the server's two CPUs to themselves
    calls_per_hour: int = 10  # from one address
    key_checks_per_hour: int = 20  # from one address: the desk is not a key checker
    hello_timeout_s: float = 10.0  # the page says who answers within this, or the line is closed
    cap_usd: float = 0.50  # the default spending cap per call on the visitor's key
    max_cap_usd: float = 2.00
    max_typed_chars: int = 300
    max_turn_s: float = 30.0  # one caller turn of speech; longer, and the turn ends there
    max_message_bytes: int = 8192  # a WebSocket message: an audio frame is 1,024 bytes
    audio_slack_s: float = 2.0  # audio may arrive this far ahead of real time (network bunching), and no further

    def describe(self) -> dict[str, Any]:
        return {"max_call_s": self.max_call_s, "concurrent_calls": self.concurrent_calls, "calls_per_hour": self.calls_per_hour,
                "cap_usd": self.cap_usd, "max_cap_usd": self.max_cap_usd, "max_typed_chars": self.max_typed_chars}


LIMITS = Limits()
# The proxy that ends TLS is trusted to say who the visitor is (X-Forwarded-For) and that they came over https
# (X-Forwarded-Proto) when it connects from loopback or a private network, as Caddy on the same host or in a container
# beside the app does. Anyone else connecting directly is not believed.
DEFAULT_TRUSTED = "127.0.0.1,::1,10.0.0.0/8,172.16.0.0/12,192.168.0.0/16,fc00::/7"

# The models a visitor may choose, with the key they bring. Haiku 5.5 first: the voice loop waits for the model's first
# words, and it is the fastest (RESULTS.md, Run 3).
MODELS = {"claude-haiku-5-5": "Claude Haiku 5.5", "claude-sonnet-5-5": "Claude Sonnet 5.5", "claude-opus-5-5": "Claude Opus 5.5"}
DEFAULT_MODEL = "claude-haiku-5-5"
KEY_SHAPE = re.compile(r"^sk-ant-[A-Za-z0-9_\-]{8,250}$")

# What one model request used, on average, in the twenty test calls with real models on 2026-11-27, as the budget gate's
# ledger recorded it: 154 requests to Haiku 5.5 (mean $0.000071) and 155 to Opus 5.5 (mean $0.0021), with the system
# prompt and tools cached. The estimate shown before a call prices these tokens at the chosen model's rates.
MEASURED_REQUEST = {"input_tokens": 3, "cache_read_tokens": 1124, "cache_write_tokens": 136, "output_tokens": 71}
# A test call made about four model requests; a full three-minute call, with a turn every eight seconds or so, about 25.
REQUESTS_SHORT_CALL, REQUESTS_FULL_CALL = 4, 25


def estimate_usd(model: str) -> dict[str, float | None]:
    """The estimated cost on the visitor's key of a short call and of a full three-minute one, from MEASURED_REQUEST."""
    from .llm import Usage, priced

    one = priced(Usage(**MEASURED_REQUEST), "anthropic", model).cost_usd
    if one is None:
        return {"per_request": None, "short_call": None, "full_call": None}
    return {"per_request": one, "short_call": one * REQUESTS_SHORT_CALL, "full_call": one * REQUESTS_FULL_CALL}


def models_offered() -> list[dict[str, Any]]:
    from .llm.prices import price_for

    out = []
    for model, label in MODELS.items():
        price = price_for("anthropic", model) or {}
        out.append({"id": model, "label": label, "default": model == DEFAULT_MODEL, "estimate_usd": estimate_usd(model),
                    "price_per_million": {"input": price.get("input"), "output": price.get("output")}})
    return out


# ---- the server's own keys stay out of reach ----------------------------------------------------------------------------
PROVIDER_ENV = ("OPENAI_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY", "OPENROUTER_API_KEY")


def strip_provider_keys(env: dict[str, str] | os._Environ = os.environ) -> list[str]:
    """Remove every provider key and Anthropic setting from the environment, so no visitor can spend the operator's
    credit: ANTHROPIC_* (key, token, profile, base URL, federation), and the other providers' keys. Returns the names."""
    names = [n for n in list(env) if n.startswith("ANTHROPIC_") or n in PROVIDER_ENV]
    for n in names:
        del env[n]
    return names


def anthropic_url() -> str:
    """Where the visitor's key is sent: the Anthropic API, unless the operator points it at a test double."""
    return (os.environ.get("VOICE_DESK_ANTHROPIC_URL") or ANTHROPIC_URL).rstrip("/")


# ---- redaction ----------------------------------------------------------------------------------------------------------
KEY_PATTERN = re.compile(r"sk-ant-[A-Za-z0-9_\-]{4,}")


class Redactor:
    """Masks the keys of live calls, and anything shaped like an Anthropic key, in text bound for a log."""

    def __init__(self) -> None:
        self.live: set[str] = set()

    def add(self, key: str) -> None:
        self.live.add(key)

    def forget(self, key: str | None) -> None:
        self.live.discard(key or "")

    def __call__(self, text: str) -> str:
        for key in list(self.live):
            if key and key in text:
                text = text.replace(key, "sk-ant-[redacted]")
        return KEY_PATTERN.sub("sk-ant-[redacted]", text)


REDACT = Redactor()


class RedactingStream(io.TextIOBase):
    """sys.stdout or sys.stderr, with every write passed through the redactor first. Public mode installs it before the
    server configures its logging, so access lines, error logs and tracebacks are all masked."""

    def __init__(self, stream, redact: Callable[[str], str] = REDACT):
        self.stream, self.redact = stream, redact

    def write(self, text: str) -> int:
        self.stream.write(self.redact(text))
        return len(text)

    def flush(self) -> None:
        self.stream.flush()

    def isatty(self) -> bool:
        return self.stream.isatty()

    def fileno(self) -> int:
        return self.stream.fileno()

    @property
    def encoding(self):  # type: ignore[override]
        return getattr(self.stream, "encoding", "utf-8")


# ---- the line: one call at a time, and calls per address ----------------------------------------------------------------
@dataclass
class Refusal:
    why: str  # busy | limit | checks
    wait_s: int
    message: str

    def as_message(self) -> dict[str, Any]:
        return {"type": "refused", "why": self.why, "wait_s": self.wait_s, "message": self.message}


def minutes(s: float) -> str:
    s = max(0, int(math.ceil(s)))
    if s < 60:
        return f"{s} s"
    m, rest = divmod(s, 60)
    return f"{m} min {rest:02d} s" if rest else f"{m} min"


@dataclass
class Line:
    """Who is on the line, and how many calls each address has made in the last hour. All in memory: a restart clears it."""

    limits: Limits = LIMITS
    clock: Callable[[], float] = time.monotonic
    calls: dict[str, float] = field(default_factory=dict)  # a call's token -> when it started
    made: dict[str, deque] = field(default_factory=dict)  # address -> when its calls started, the last hour
    checks: dict[str, deque] = field(default_factory=dict)  # address -> when its keys were checked, the last hour

    def _recent(self, book: dict[str, deque], address: str, now: float) -> deque:
        times = book.setdefault(address, deque())
        while times and times[0] <= now - 3600:
            times.popleft()
        return times

    def wait_s(self) -> int:
        """At most how long until the line is free: the call on it ends by its time limit."""
        if len(self.calls) < self.limits.concurrent_calls:
            return 0
        now = self.clock()
        return int(math.ceil(max(0.0, min(self.calls.values()) + self.limits.max_call_s + 10 - now)))

    def state(self) -> dict[str, Any]:
        return {"busy": len(self.calls) >= self.limits.concurrent_calls, "wait_s": self.wait_s(), "max_call_s": self.limits.max_call_s}

    def take(self, address: str) -> tuple[str | None, Refusal | None]:
        """Take the line for a caller at `address`, or say why not. Runs without awaiting, so two callers cannot both win."""
        now = self.clock()
        if len(self.calls) >= self.limits.concurrent_calls:
            wait = self.wait_s()
            return None, Refusal("busy", wait, f"The line is busy: someone else is talking to the desk, and it takes one call "
                                               f"at a time. Calls end after {minutes(self.limits.max_call_s)}, so it is free "
                                               f"in {minutes(wait)} at most. Try again then.")
        made = self._recent(self.made, address, now)
        if len(made) >= self.limits.calls_per_hour:
            wait = made[0] + 3600 - now
            return None, Refusal("limit", int(math.ceil(wait)), f"This address has made {len(made)} calls in the last hour, "
                                                                 f"the most the desk takes. The next one is possible in "
                                                                 f"{minutes(wait)}.")
        token = uuid.uuid4().hex
        self.calls[token] = now
        made.append(now)
        return token, None

    def release(self, token: str | None, address: str | None = None, uncount: bool = False) -> None:
        """Free the line. `uncount`: the call never started (the key was refused), so it does not count for the address."""
        started = self.calls.pop(token or "", None)
        if uncount and address is not None and started is not None:
            made = self.made.get(address)
            if made and started in made:
                made.remove(started)

    def check_allowed(self, address: str) -> Refusal | None:
        now = self.clock()
        checks = self._recent(self.checks, address, now)
        if len(checks) >= self.limits.key_checks_per_hour:
            wait = checks[0] + 3600 - now
            return Refusal("checks", int(math.ceil(wait)), f"This address has had {len(checks)} keys checked in the last "
                                                           f"hour, the most the desk does. Try again in {minutes(wait)}.")
        checks.append(now)
        return None


class Pacer:
    """Audio may not arrive faster than it is spoken. A caller's frames come in real time, give or take the network's
    bunching (`slack_s`); a client that sends more is sending something else, and the frames beyond are dropped
    before they reach the speech models."""

    def __init__(self, slack_s: float = LIMITS.audio_slack_s, rate: int = 16_000, clock: Callable[[], float] = time.monotonic):
        self.slack_s, self.rate, self.clock = slack_s, rate, clock
        self.start = clock()
        self.samples = 0

    def allow(self, samples: int) -> bool:
        if self.samples + samples > (self.clock() - self.start + self.slack_s) * self.rate:
            return False
        self.samples += samples
        return True


@dataclass
class PublicDesk:
    """Public mode's state and settings: the limits, the line, the proxies trusted, and any extra page origins."""

    limits: Limits = LIMITS
    trusted_proxies: str = DEFAULT_TRUSTED
    origins: tuple[str, ...] = ()  # pages other than the desk's own that may open a call (none by default)
    line: Line | None = None

    def __post_init__(self) -> None:
        if self.line is None:
            self.line = Line(self.limits)

    consent_line: str | None = None  # VOICE_DESK_CONSENT in public mode: said after the AI disclosure

    def call_settings(self):
        from .call import Settings

        # Masked: the transcript the visitor's page gets at the end is the call log's, names and numbers masked.
        return Settings(max_call_s=self.limits.max_call_s, max_turn_s=self.limits.max_turn_s, mask=True,
                        consent_line=self.consent_line)

    def describe(self) -> dict[str, Any]:
        """The public part of /api/config: what the page shows a visitor before they call."""
        return {"limits": self.limits.describe(), "models": models_offered(), "default_model": DEFAULT_MODEL,
                "estimate_basis": "the mean use of a model request in the twenty test calls of 2026-11-27, priced at the "
                                  f"model's rates, for {REQUESTS_SHORT_CALL} requests (a short call) and "
                                  f"{REQUESTS_FULL_CALL} (a full {minutes(self.limits.max_call_s)})",
                "recorded_url": RECORDED_URL, "repo": REPO, "console_url": "https://console.anthropic.com/"}

    def origin_allowed(self, origin: str | None, scheme: str, host: str) -> bool:
        """A WebSocket may be opened by the desk's own page (scheme and host as the proxy says the visitor sees them),
        or by a client that is not a browser page (no Origin). Another site's page may not use the desk."""
        if not origin:
            return True
        own = ("https://" if scheme in ("https", "wss") else "http://") + host
        return origin == own or origin in self.origins


# ---- the visitor's key ------------------------------------------------------------------------------------------------
@dataclass
class KeyCheck:
    ok: bool
    problem: str = ""
    models: list[str] = field(default_factory=list)  # which of MODELS the key may use

    def as_dict(self) -> dict[str, Any]:
        return {"ok": self.ok, "problem": self.problem, "models": self.models}


def explain(exc: BaseException) -> str:
    """Anthropic's error as a sentence a visitor understands. Never holds the key: the SDK does not put it in messages,
    and the result is redacted all the same."""
    import anthropic

    status = getattr(exc, "status_code", None)
    body = getattr(exc, "body", None)
    message = ""
    if isinstance(body, dict):
        error = body.get("error") if isinstance(body.get("error"), dict) else {}
        message = str(error.get("message") or "")
    message = message or str(getattr(exc, "message", "") or "")
    if isinstance(exc, anthropic.AuthenticationError):
        text = "Anthropic says this key is not valid (401). Check that it was copied in full, or make a new one."
    elif isinstance(exc, anthropic.PermissionDeniedError):
        text = "Anthropic says this key may not do that (403). Check the key's workspace and its access in the Console."
    elif "credit balance" in message.lower() or status == 402:
        text = "The account behind this key has no credit left (Anthropic: “credit balance too low”). Add credit in the Console, or use the stand-in."
    elif isinstance(exc, anthropic.RateLimitError):
        text = "Anthropic is rate-limiting this key (429). Wait a minute and try again."
    elif status == 529 or isinstance(exc, getattr(anthropic, "OverloadedError", ())):
        text = "Anthropic is overloaded right now (529). Try again in a minute, or use the stand-in."
    elif isinstance(exc, anthropic.NotFoundError):
        text = "Anthropic does not offer that model to this key (404)."
    elif isinstance(exc, anthropic.APITimeoutError):
        text = "Anthropic did not answer in time. Try again in a minute."
    elif isinstance(exc, anthropic.APIConnectionError):
        text = "The desk could not reach Anthropic. Try again in a minute."
    elif isinstance(exc, anthropic.APIStatusError):
        text = f"Anthropic answered with an error ({status}): {message[:200] or 'no message'}."
    else:
        text = f"Something went wrong on the desk ({type(exc).__name__})."
    return REDACT(text)


def _client(key: str, timeout: float, retries: int):
    import anthropic

    # An explicit api_key means the SDK reads no credential from the environment; the base URL is set here too, so
    # neither ANTHROPIC_BASE_URL nor anything a visitor sends can move it.
    return anthropic.Anthropic(api_key=key, base_url=anthropic_url(), max_retries=retries, timeout=timeout)


def check_key_sync(key: str, model: str | None = None) -> KeyCheck:
    """GET /v1/models with the key: free, and it says whether the key works and which models it may use."""
    if not KEY_SHAPE.match(key or ""):
        return KeyCheck(False, "That does not look like an Anthropic API key: they start with “sk-ant-”. Copy it again from the Console.")
    try:
        page = _client(key, timeout=10.0, retries=0).models.list(limit=100)
        have = {m.id for m in page.data}
    except Exception as exc:  # noqa: BLE001 - every failure becomes a sentence
        return KeyCheck(False, explain(exc))
    usable = [m for m in MODELS if m in have]
    if model and model not in have:
        return KeyCheck(False, f"The key works, but Anthropic does not list {MODELS.get(model, model)} for it. Choose another model.", usable)
    return KeyCheck(True, "", usable)


async def check_key(key: str, model: str | None = None) -> KeyCheck:
    return await asyncio.to_thread(check_key_sync, key, model)


def visitor_agent(key: str, model: str, cap_usd: float, desk):
    """The agent on the visitor's key: Claude at effort low, its spend counted against the cap."""
    from .agent import Agent, Spend
    from .llm.anthropic_llm import AnthropicLLM

    llm = AnthropicLLM(model, client=_client(key, timeout=30.0, retries=1))
    return Agent(llm, desk, effort="low", spend=Spend(cap_usd))


def parse_cap(value: Any, limits: Limits = LIMITS) -> float:
    try:
        cap = float(value)
    except (TypeError, ValueError):
        return limits.cap_usd
    if not math.isfinite(cap):
        return limits.cap_usd
    return round(min(max(cap, 0.01), limits.max_cap_usd), 2)
