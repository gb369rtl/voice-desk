"""What the server runs, chosen once at start and said plainly: the speech engines and the agent.

Speech engines (`--engines`, or VOICE_DESK_ENGINES):

- `auto` (the default): the real engines (Silero VAD, faster-whisper, Piper) when the
  speech extra is installed and the model files are here, the stand-ins otherwise.
- `local`: the real engines, or stop with a message saying what is missing.
- `standin`: loudness for voice detection, typed text for what the caller said, a tone
  for the agent's voice.

The agent (`--llm`, or VOICE_DESK_LLM, as provider:model):

- a model named there is used when its provider's key is in the environment; without
  the key the rule-based stand-in answers, and the console says why;
- `local:<model>` is a model server on the user's own machine (Ollama by default, at
  LOCAL_LLM_BASE_URL), and `compat:<model>` any OpenAI-compatible endpoint (COMPAT_LLM_BASE_URL).
  No key is needed for local, and it costs nothing in API fees. The server is asked for its
  models at start (one request, three seconds at most): if it is not there, or lacks the
  model, the rule-based stand-in answers and the console says where it looked;
- with no model named, ANTHROPIC_API_KEY alone selects Claude Haiku 5.5, the model this
  project suggests for the live voice loop; with no key at all, the rule-based stand-in.
- effort (`--effort`, or VOICE_DESK_EFFORT): how hard the model thinks before it writes. A
  Claude model runs at `low` unless told otherwise, because the time to its first words is the
  time the caller waits; `none` sends no effort and leaves the provider's default.

The choice and the reason for it are served at /api/config and shown in the console, so
nobody mistakes the stand-ins for the real thing. No key is ever shown or stored.
"""

from __future__ import annotations

import math
import os
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from importlib.metadata import PackageNotFoundError, version

from .history import engine_labels, is_standin
from .models import WHISPER, missing_denoiser, missing_for_serving, missing_packages


def _version() -> str:
    try:
        return version("voice-desk")
    except PackageNotFoundError:
        return "unknown"

VOICE_MODEL = "anthropic:claude-haiku-5-5"  # with ANTHROPIC_API_KEY set and no model named
EFFORTS = ("low", "medium", "high", "xhigh", "max", "none")


def effort_for(spec: str | None, asked: str | None = None) -> str | None:
    """The effort sent with each request: as asked, else `low` for a Claude model (both Haiku 5.5 and Opus 5.5 accept it),
    else none, since other providers' models may not take one."""
    if asked == "none" or spec is None:
        return None
    if asked:
        return asked
    return "low" if spec.startswith("anthropic:") else None


@dataclass
class Setup:
    make_engines: Callable[[], Any]
    make_agent: Callable[[Any], Any]
    engines: dict[str, str]  # what each engine is called, from Engines.describe()
    engines_reason: str
    agent_spec: str | None  # None: the rule-based stand-in
    agent_reason: str
    notes: list[str] = field(default_factory=list)
    effort: str | None = None

    def describe(self) -> dict[str, Any]:
        standin = is_standin(self.engines)
        return {
            "version": _version(),
            "engines": {"mode": "standin" if standin else "local", "standin": standin, "reason": self.engines_reason,
                        "stages": engine_labels(self.engines)},
            "agent": {"spec": self.agent_spec, "standin": self.agent_spec is None,
                      "label": self.agent_spec or "rule-based stand-in", "reason": self.agent_reason, "effort": self.effort},
            "notes": self.notes,
        }


def standins(turn: str = "silence+text") -> Callable[[], Any]:
    def make():
        from .engines.turn import SilencePolicy
        from .server import standin_engines

        engines = standin_engines()
        if turn == "silence":
            engines.turn = SilencePolicy(600)
        return engines

    return make


def cpu_threads(asked: int | None = None) -> int | None:
    """How many threads Whisper and Piper should use: as asked, else the CPUs this process may run on, counting a
    container's CPU limit (cgroup v2 cpu.max), when that is under four; else None, for the libraries' own defaults.
    Under `docker run --cpus 2` on a large machine the libraries see every core and start a thread for each, which then
    wait their turn for two CPUs' worth of time; on a two-CPU server they see two."""
    if asked:
        return asked
    n = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 4)
    try:
        quota, period = Path("/sys/fs/cgroup/cpu.max").read_text().split()[:2]
        if quota != "max":
            n = min(n, max(1, math.ceil(int(quota) / int(period))))
    except (OSError, ValueError):
        pass
    return n if n < 4 else None


def choose_engines(mode: str, models: Path, whisper: str = WHISPER, turn: str = "silence+text",
                   threads: int | None = None, denoise: str | None = None) -> tuple[Callable[[], Any], str, list[str]]:
    """The engine factory, the reason it was chosen, and any notes. Raises SystemExit for `local` when it cannot run.
    `denoise="dtln"` puts noise suppression (engines/denoise.py) in front of the voice detector and the recogniser."""
    notes: list[str] = []
    if denoise == "off":
        denoise = None
    if turn == "smart-turn" and mode != "local":
        smart_note = "Smart Turn needs the real engines, so with the stand-ins the turn ends by silence and text."
    else:
        smart_note = ""
    if mode == "standin":
        if denoise:
            notes.append("Noise suppression was asked for, but the stand-ins take typed text and a loudness threshold: it needs the real engines.")
        return standins(turn), "Stand-ins, as asked (--engines standin).", ([smart_note] if smart_note else []) + notes
    packages = missing_packages()
    missing = missing_for_serving(models, whisper, turn)
    if mode == "auto" and turn == "smart-turn" and missing == ["smart-turn-v3.onnx"]:
        notes.append("Smart Turn was asked for but smart-turn-v3.onnx is not in the models folder, so the turn ends by silence and text.")
        turn, missing = "silence+text", []
    if packages:
        why = f"the speech extra is not installed ({', '.join(packages)} missing; uv sync --extra speech)"
    elif missing and mode == "auto":
        why = f"the speech models are not in {models} ({', '.join(missing)} missing; voice-desk models fetch)"
    else:
        why = ""
    if why and mode == "local":
        raise SystemExit(f"--engines local cannot run: {why}.")
    if why:
        if denoise:
            notes.append("Noise suppression was asked for, but it needs the real engines.")
        return standins(turn), f"Stand-ins, because {why}.", notes + ([smart_note] if smart_note else [])
    if denoise and (lost := missing_denoiser(models)):
        problem = f"--denoise {denoise} needs {', '.join(lost)} in {models} (voice-desk models fetch)"
        if mode == "local":
            raise SystemExit(f"--engines local cannot run: {problem}.")
        notes.append(f"{problem[0].upper()}{problem[1:]}, so the microphone is not cleaned.")
        denoise = None
    if mode == "local" and missing:
        notes.append(f"Missing at start: {', '.join(missing)}. faster-whisper downloads its model on first use.")
    from .harness import local_engines

    try:
        make = local_engines(turn, whisper, models, threads=cpu_threads(threads), denoise=denoise)
    except Exception as exc:  # a broken or partial model file, an onnxruntime that will not load
        if mode == "local":
            raise SystemExit(f"--engines local could not load the speech models: {type(exc).__name__}: {exc}") from exc
        return standins(turn), f"Stand-ins, because the speech models in {models} failed to load ({type(exc).__name__}: {exc}).", notes
    reason = f"Real speech models, loaded from {models.as_posix().rstrip('/')}/."
    return (lambda: make(None)), reason + (" The microphone is cleaned of noise first (DTLN)." if denoise else ""), notes


def choose_agent(spec: str | None, first_text_delay: float = 0.0, env: dict[str, str] | None = None,
                 effort: str | None = None) -> tuple[Callable[[Any], Any], str | None, str]:
    """The agent factory, the model spec (None for the rule-based stand-in), and the reason. `effort` is as asked
    (see effort_for); the agent gets the effort that applies to the chosen model."""
    from .agent import Agent
    from .llm import check_endpoint, has_credentials, make_llm, parse_spec
    from .llm.factory import KEY_VARS as KEY_VARS_BY_PROVIDER
    from .policy import policy_llm

    env = os.environ if env is None else env

    def rule_based(desk):
        return Agent(policy_llm(first_text_delay=first_text_delay), desk)

    def has_key(provider: str) -> bool:
        if env is os.environ:
            return has_credentials(provider)  # the key is optional for local:, and compat: needs its base URL instead
        # An environment given for a test: has_credentials's own rule, read from it.
        if provider in ("scripted", "local"):
            return True
        if provider == "compat":
            return bool(env.get("COMPAT_LLM_BASE_URL"))
        return any(env.get(v) for v in KEY_VARS_BY_PROVIDER[provider])

    if spec:
        try:
            provider, model = parse_spec(spec)
        except ValueError as exc:
            raise SystemExit(f"--llm / VOICE_DESK_LLM: {exc}") from exc
        if not has_key(provider):
            keys = "COMPAT_LLM_BASE_URL" if provider == "compat" else " or ".join(KEY_VARS_BY_PROVIDER[provider])
            return rule_based, None, f"{spec} was asked for, but {keys} is not set, so the rule-based stand-in answers."
        reason = f"{spec}, as asked."
        if provider in ("local", "compat"):  # a server of the user's: is it there, with that model?
            check = check_endpoint(provider, model=model)
            if not check.ok:
                return rule_based, None, f"{check.message} So the rule-based stand-in answers."
            reason = (f"{spec}, as asked: a local model, no API cost. {check.message}" if provider == "local"
                      else f"{spec}, as asked, through an OpenAI-compatible endpoint. {check.message}")
    elif has_key("anthropic"):
        spec, reason = VOICE_MODEL, "ANTHROPIC_API_KEY is set and no model was named, so Claude Haiku 5.5, the model suggested for the voice loop."
    else:
        return rule_based, None, "No model key is set, so the rule-based stand-in answers. Set VOICE_DESK_LLM and the provider's key to use a model."
    try:
        make_llm(spec)  # builds the client only; nothing is sent
    except Exception as exc:
        return rule_based, None, f"{spec} could not be set up ({type(exc).__name__}: {exc}), so the rule-based stand-in answers."
    chosen_effort = effort_for(spec, effort)
    from .agent import Spend

    return (lambda desk: Agent(make_llm(spec), desk, effort=chosen_effort, spend=Spend())), spec, reason


def resolve(engines: str = "auto", models: str | Path = "models", whisper: str = WHISPER, turn: str = "silence+text",
            llm: str | None = None, first_text_delay: float = 0.0, effort: str | None = None, threads: int | None = None,
            denoise: str | None = None) -> Setup:
    make_engines, engines_reason, notes = choose_engines(engines, Path(models), whisper, turn, threads, denoise)
    make_agent, spec, agent_reason = choose_agent(llm, first_text_delay, effort=effort)
    names = make_engines().describe()
    return Setup(make_engines, make_agent, names, engines_reason, spec, agent_reason, notes, effort_for(spec, effort))
