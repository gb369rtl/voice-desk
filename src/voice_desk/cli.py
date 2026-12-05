"""voice-desk: the call console, the test calls, and the speech models.

    voice-desk serve [--host 127.0.0.1] [--port 8030] [--engines auto|standin|local] [--llm provider:model] [--fetch-models]
    voice-desk serve --public          public mode (or PUBLIC_MODE=1): for a shared server behind a TLS proxy (public.py)
    voice-desk dial ws://127.0.0.1:8030/ws [--calls 5]   a scripted caller over the WebSocket, timed at its ear (dial.py)
    voice-desk measure [--engines standin|local] [--turn silence+text|silence|smart-turn] [--model-delay 0.4] [--out results/]
                       [--llm provider:model] [--effort low]     a real model in place of the rule-based agent
    voice-desk gate [--results run.json] [--junit gate.xml]   the test calls' failure counts against thresholds; exit 1 on a regression (gate.py)
    voice-desk models list|fetch       the speech models' files, sizes, sources and whether they are here
    voice-desk hear "uh-huh" "no"      what Whisper writes for each line in the caller voices, and whether it is a backchannel
    voice-desk replay build [--out _site]   the recorded calls in replay/data/ as static pages (see replay.py)
    voice-desk purge --older-than-days 30  delete older calls from the call log

`serve --engines auto` (the default) runs Silero VAD, faster-whisper and Piper when the
speech extra is installed and the models are in models/, and the stand-ins otherwise:
loudness for voice detection, typed text for what the caller said, a tone for the agent's
voice. The agent is the rule-based stand-in unless a model is named (--llm or
VOICE_DESK_LLM) or ANTHROPIC_API_KEY is set; keys come only from the environment.
Every flag of serve also reads a VOICE_DESK_* variable (see README).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import statistics
import sys
from pathlib import Path

from .models import WHISPER, models_dir
from .noise import KINDS as NOISE_KINDS
from .runtime import EFFORTS


def make_turn(name: str, models: Path):
    from .engines.turn import SilencePolicy, SilenceTextPolicy, SmartTurnPolicy

    if name == "silence":
        return lambda: SilencePolicy(600)
    if name == "smart-turn":
        return lambda: SmartTurnPolicy(models / "smart-turn-v3.onnx")
    return lambda: SilenceTextPolicy()


def _env(name: str, default=None):
    return os.environ.get(f"VOICE_DESK_{name}") or default


def _pct(xs: list[float], q: float) -> float | None:
    if not xs:
        return None
    s = sorted(xs)
    return s[min(len(s) - 1, int(round(q * (len(s) - 1))))]


def summarise(results: list[dict]) -> dict:
    ttfa = [x for r in results for x in r["ttfa_ms"]]
    interrupt = [x for r in results for x in r["interrupt_ms"]]
    first_text = [t["stages"]["llm_first_text"] for r in results for t in r.get("turns", [])
                  if (t.get("stages") or {}).get("llm_first_text") is not None]  # the model's first words, from the server's clock
    return {
        "calls": len(results), "turns_timed": len(ttfa),
        "ttfa_ms": {"median": statistics.median(ttfa) if ttfa else None, "p95": _pct(ttfa, 0.95), "max": max(ttfa) if ttfa else None},
        "llm_first_text_ms": {"n": len(first_text), "median": statistics.median(first_text) if first_text else None,
                              "p95": _pct(first_text, 0.95), "max": max(first_text) if first_text else None},
        "interrupt_to_silence_ms": {"n": len(interrupt), "median": statistics.median(interrupt) if interrupt else None,
                                    "p95": _pct(interrupt, 0.95), "max": max(interrupt) if interrupt else None},
        "missed_barge_ins": sum(r["missed_barge_ins"] for r in results),
        "false_stops": sum(r["false_stops"] for r in results),
        "false_pauses": sum(r["false_pauses"] for r in results),
        "false_interruptions_resumed": sum(r["false_interruptions_resumed"] for r in results),
        "false_cutoffs": sum(r["false_cutoffs"] for r in results),
        "numbers_misheard": sum(r["numbers_misheard"] for r in results),
        "wrong_numbers_acted_on": sum(r["wrong_numbers_acted_on"] for r in results),
        "claims_blocked": sum(r.get("claims_blocked", 0) for r in results),
        "completed": sum(1 for r in results if r["completed"]),
    }


def agent_for_measure(args: argparse.Namespace):
    """The rule-based agent with its set wait, or the model named by --llm, which must have its key: a measurement
    never falls back to the stand-in quietly. Returns the factory, the spec (None for the rule-based agent) and the effort."""
    from .harness import policy_agent
    from .runtime import choose_agent, effort_for

    if not args.llm:
        return policy_agent(args.model_delay), None, None
    make, spec, why = choose_agent(args.llm, effort=args.effort)
    if spec is None:
        raise SystemExit(f"measure --llm: {why}")
    return make, spec, effort_for(spec, args.effort)


def agent_tag(spec: str | None, effort: str | None, model_delay: float) -> str:
    """How the agent is named in the result file: '400ms' for the rule-based agent, else the model and its effort."""
    if spec is None:
        return f"{int(model_delay * 1000)}ms"
    provider, _, model = spec.partition(":")
    model = Path(model).stem if provider == "scripted" else model
    return re.sub(r"[^a-z0-9.]+", "-", f"{provider}-{model}".lower()).strip("-") + (f"-effort-{effort}" if effort else "")


async def _measure(args: argparse.Namespace, make_agent) -> dict:
    from .harness import PiperVoice, ToneVoice, load_calls, local_engines, run_call, scripted_engines
    from .noise import make_noise
    from .store import Store

    store = Store(args.db)
    models = models_dir(args.models)
    if args.denoise != "off" and args.engines != "local":
        raise SystemExit("measure --denoise needs --engines local: the stand-ins take typed text and a loudness threshold")
    if args.engines == "local":
        engines = local_engines(args.turn, args.whisper, models, denoise=None if args.denoise == "off" else args.denoise)
        voice = PiperVoice(models / "en_GB-alan-medium.onnx")  # the caller speaks with a second Piper voice
        crowd = [voice, PiperVoice(models / "en_US-lessac-medium.onnx")]  # who talks in the babble and on the TV
    else:
        engines, voice = scripted_engines(args.tts_delay, make_turn(args.turn, models)), None
        crowd = [ToneVoice()]
    calls = load_calls(args.calls)
    if args.only:
        calls = [c for c in calls if c.name in args.only.split(",")]
    if args.noise:  # every call gets this noise, at this level, whatever it had
        for c in calls:
            c.noise, c.noise_snr_db = args.noise, 10.0 if args.snr is None else args.snr
    results = []
    for call in calls:
        print(f"  {call.name} ...", end="", flush=True)
        r = await run_call(call, make_agent, engines, store=store, voice=voice,
                           noise=make_noise(call.noise, crowd, seed=call.seed) if call.noise_snr_db is not None else None)
        print(f" first audio {r['ttfa_ms']} ms, interruptions {r['interrupt_ms']} ms, completed {r['completed']}", flush=True)
        results.append(r)
    return {"summary": summarise(results), "calls": results}


def _on(value: str | None) -> bool:
    return (value or "0").strip().lower() not in ("0", "false", "no", "off", "")


def _days(value: str | None) -> float | None:
    return float(value) if value not in (None, "") else None


def measure_args(m: argparse.ArgumentParser) -> None:
    """The arguments that say which calls to run and how: for `measure`, and for `gate` when it runs them itself."""
    m.add_argument("--calls", default=str(Path(__file__).with_name("calls.yaml")))
    m.add_argument("--only", help="comma-separated call names")
    m.add_argument("--out", type=Path, default=Path("results"))
    m.add_argument("--db", default="data/calls.db")
    m.add_argument("--model-delay", type=float, default=0.4, help="the stand-in agent's time to first text, in seconds")
    m.add_argument("--llm", default=_env("LLM"), help="provider:model in place of the rule-based agent; its key must be set")
    m.add_argument("--effort", choices=EFFORTS, default=_env("EFFORT"), help="the model's effort (default: low for Claude)")
    m.add_argument("--tts-delay", type=float, default=0.0, help="the stand-in voice's synthesis delay, in ms")
    m.add_argument("--turn", choices=("silence+text", "silence", "smart-turn"), default="silence+text")
    m.add_argument("--engines", choices=("standin", "local"), default="standin",
                   help="local: Silero VAD, faster-whisper on the CPU, Piper, and a Piper voice for the caller (models/ must be fetched)")
    m.add_argument("--whisper", default=WHISPER, help="the faster-whisper model for --engines local")
    m.add_argument("--models", default=None, help="the folder of speech models (default models/, or VOICE_DESK_MODELS)")
    m.add_argument("--noise", choices=NOISE_KINDS, default=None,
                   help="put this kind of background noise on every call (with --snr), in place of the calls' own white noise")
    m.add_argument("--snr", type=float, default=None, help="the noise's level under the caller's speech, in dB (with --noise; default 10)")
    m.add_argument("--denoise", choices=("off", "dtln"), default="off", help="noise suppression on the microphone (--engines local only)")


def run_measure(args: argparse.Namespace) -> tuple[dict, Path]:
    """Run the test calls as `measure` does, write the results file, and return the results and where they are."""
    from .measure_info import describe

    make_agent, spec, effort = agent_for_measure(args)
    result = asyncio.run(_measure(args, make_agent))
    agent = f"the agent: {spec}" + (f" at effort {effort}" if effort else "") if spec else "the rule-based agent"
    result["settings"] = {"model_delay_s": None if spec else args.model_delay, "llm": spec, "effort": effort,
                          "tts_delay_ms": args.tts_delay, "turn": args.turn, "engines": args.engines,
                          "noise": args.noise, "snr_db": args.snr if args.noise else None, "denoise": args.denoise,
                          "described": ("Silero VAD, faster-whisper " + args.whisper + " (CPU, int8), Piper en_US-lessac-medium; the caller is Piper "
                                        "en_GB-alan-medium" if args.engines == "local" else "stand-in: loudness VAD, scripted recogniser, tone voice")
                                       + "; " + agent}
    result["machine"] = describe()
    args.out.mkdir(parents=True, exist_ok=True)
    noisy = f"-{args.noise}-{args.snr:g}db" if args.noise and args.snr is not None else f"-{args.noise}" if args.noise else ""
    cleaned = f"-{args.denoise}" if args.denoise != "off" else ""
    path = args.out / f"calls-{args.engines}-{args.turn.replace('+', '-')}-{agent_tag(spec, effort, args.model_delay)}{noisy}{cleaned}.json"
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result, path


def gate(args: argparse.Namespace) -> int:
    from . import gate as checks

    try:
        if args.results:
            run, source = checks.load_results(args.results), str(args.results)
        else:
            run, path = run_measure(args)
            source = f"{run['summary']['calls']} test calls just run ({path})"
        limits = checks.thresholds(args.thresholds, args.max_p95_ms, calls=run["summary"]["calls"])
    except (OSError, ValueError) as exc:
        print(f"voice-desk gate: {exc}", file=sys.stderr)
        return 2
    results = checks.evaluate(checks.counts(run, args.calls), limits)
    print(checks.report(results, source))
    if args.junit:
        args.junit.parent.mkdir(parents=True, exist_ok=True)
        args.junit.write_text(checks.junit(results), encoding="utf-8")
    return 0 if all(c.passed for c in results) else 1


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="voice-desk", description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="command", required=True)
    s = sub.add_parser("serve", help="the call console and its WebSocket")
    s.add_argument("--host", default=_env("HOST", "127.0.0.1"), help="the address to listen on (default 127.0.0.1; there is no login)")
    s.add_argument("--port", type=int, default=int(_env("PORT", 8030)))
    s.add_argument("--engines", choices=("auto", "standin", "local"), default=_env("ENGINES", "auto"),
                   help="auto: the speech models if they are here, stand-ins if not")
    s.add_argument("--turn", choices=("silence+text", "silence", "smart-turn"), default=_env("TURN", "silence+text"))
    s.add_argument("--llm", default=_env("LLM"), help="provider:model for the agent; its key comes from the environment")
    s.add_argument("--effort", choices=EFFORTS, default=_env("EFFORT"),
                   help="how hard the model thinks before it writes (default: low for Claude, none for other providers)")
    s.add_argument("--whisper", default=_env("WHISPER", WHISPER), help="the faster-whisper model for the real engines")
    s.add_argument("--models", default=None, help="the folder of speech models (default models/, or VOICE_DESK_MODELS)")
    s.add_argument("--fetch-models", action="store_true", default=_env("FETCH_MODELS", "0") not in ("0", "false", "no"),
                   help="download any missing speech models before starting; if that fails, start with the stand-ins")
    s.add_argument("--model-delay", type=float, default=0.0, help="the stand-in agent's time to first text, in seconds")
    s.add_argument("--db", default=_env("DB", "data/calls.db"))
    s.add_argument("--public", action="store_true", default=_on(os.environ.get("PUBLIC_MODE")),
                   help="public mode (PUBLIC_MODE=1): no server key, visitors' own keys, one call at a time, nothing kept")
    s.add_argument("--mask", action=argparse.BooleanOptionalAction, default=_on(_env("MASK", "1")),
                   help="mask names, phone numbers, emails, card and ID numbers in the stored call log (default on; "
                        "always on in public mode)")
    s.add_argument("--retention-days", type=float, default=_days(_env("RETENTION_DAYS")),
                   help="delete calls older than this many days; 0 keeps nothing once a call ends (default: keep)")
    s.add_argument("--consent", nargs="?", const="on", default=_env("CONSENT"),
                   help="say a line after the AI disclosure: 'on' for one that says what is kept, or the text to say")
    s.add_argument("--mcp-config", default=_env("MCP_CONFIG"),
                   help="a JSON file of MCP servers whose tools the agent gets (mcp.py); not in public mode")
    s.add_argument("--denoise", choices=("off", "dtln"), default=_env("DENOISE", "off"),
                   help="experimental noise suppression on the microphone before the voice detector and the recogniser: dtln "
                        "(adds 24 ms). Off by default, because in the measured test calls it never helped (README, "
                        "Noise); not in public mode")
    s.add_argument("--threads", type=int, default=int(_env("THREADS", 0)) or None,
                   help="CPU threads for Whisper and Piper (default: the container's CPU limit when it is under 4, else theirs)")
    d = sub.add_parser("dial", help="ring the desk over its WebSocket with a scripted caller, and time it at the caller's ear")
    d.add_argument("url", help="ws://127.0.0.1:8030/ws, or wss://host/ws through a proxy")
    d.add_argument("--calls", type=int, default=1, help="how many calls, one after another")
    d.add_argument("--voice", default=None, help="the caller's Piper voice (default models/en_GB-alan-medium.onnx)")
    d.add_argument("--model", default=None, help="a Claude model id: the key is read from VOICE_DESK_DIAL_KEY")
    d.add_argument("--cap", type=float, default=0.10, help="the spending cap per call, with a key")
    d.add_argument("--origin", default=None, help="the Origin header to send, as the desk's own page would")
    d.add_argument("--out", type=Path, default=None, help="write the calls and their summary here, as JSON")
    m = sub.add_parser("measure", help="run the scripted test calls in real time and write the results")
    measure_args(m)
    g = sub.add_parser("gate", help="check the test calls' failure counts against thresholds, and exit 1 on a regression (gate.py)")
    g.add_argument("--results", type=Path, help="check a run of `measure` already made (its JSON) instead of running the calls")
    g.add_argument("--thresholds", type=Path, help="a YAML or JSON file of limits that replace the defaults, e.g. {false_pauses: {max: 0}}")
    g.add_argument("--max-p95-ms", type=float, help="also fail when end of speech to first audio at the 95th percentile is over this "
                                                       "many ms (timing depends on the machine, so it is off by default)")
    g.add_argument("--junit", type=Path, help="write the checks as JUnit XML here, one test case per check")
    measure_args(g)
    md = sub.add_parser("models", help="list or fetch the speech model files")
    md.add_argument("action", choices=("list", "fetch"))
    md.add_argument("--models", default=None, help="the folder of speech models (default models/, or VOICE_DESK_MODELS)")
    md.add_argument("--whisper", default=_env("WHISPER", WHISPER), help="the faster-whisper model to fetch")
    h = sub.add_parser("hear", help="say each line in the Piper caller voices and print what Whisper writes (offline)")
    h.add_argument("lines", nargs="+")
    h.add_argument("--models", default=None, help="the folder of speech models (default models/, or VOICE_DESK_MODELS)")
    h.add_argument("--whisper", default=_env("WHISPER", WHISPER), help="the faster-whisper model")
    pg = sub.add_parser("purge", help="delete calls older than a number of days from the call log")
    pg.add_argument("--older-than-days", type=float, required=True)
    pg.add_argument("--db", default=_env("DB", "data/calls.db"))
    r = sub.add_parser("replay", help="the recorded calls as static pages, for GitHub Pages (replay.py)")
    r.add_argument("action", choices=("build", "snapshot", "record-typed"),
                   help="build: write the site; snapshot: copy the replayed calls out of the call log into replay/data; "
                        "record-typed: type a call into the desk on the stand-ins and store it in the call log")
    r.add_argument("lines", nargs="*", help="record-typed: what the caller types, in order; keypad:4472 keys 4472 in and presses #")
    r.add_argument("--out", type=Path, default=Path("_site"), help="build: the folder to write the site to (it is replaced)")
    r.add_argument("--data", type=Path, default=Path("replay/data"), help="the recorded calls (snapshot writes, build reads)")
    r.add_argument("--results", type=Path, default=Path("results/2026-11-27-server"), help="build: the measured runs")
    r.add_argument("--db", default=_env("DB", "data/calls.db"), help="snapshot and record-typed: the call log")
    return p


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    args = parser().parse_args(argv)

    if args.command == "serve":
        return serve(args)
    elif args.command == "dial":
        return dial(args)
    elif args.command == "measure":
        result, path = run_measure(args)
        print(json.dumps(result["summary"], indent=2))
        print(f"wrote {path}")
    elif args.command == "gate":
        return gate(args)
    elif args.command == "hear":
        return hear(args)
    elif args.command == "replay":
        return replay(args)
    elif args.command == "purge":
        from .store import Store

        print(f"deleted {Store(args.db).purge(args.older_than_days)} calls older than {args.older_than_days:g} days from {args.db}")
    elif args.command == "models":
        from . import models

        folder = models_dir(args.models)
        print(f"speech models in {folder.resolve()}:")
        for line in models.listing(folder, args.whisper):
            print("  " + line)
        if args.action == "fetch":
            problems = models.fetch(folder, args.whisper)
            for p in problems:
                print(f"problem: {p}", file=sys.stderr)
            if problems:
                return 1
            print("every model is here.")
    return 0


def hear(args: argparse.Namespace) -> int:
    """What the recogniser writes for short lines, said by both Piper voices: no timing, so it can run on a busy machine.
    Each voice speaks the lines in the order given; Piper's variation depends on what the voice said before."""
    from .call import BACKCHANNEL
    from .engines.asr import FasterWhisperAsr
    from .harness import PiperVoice
    from .models import WHISPER_REVISIONS, whisper_present

    folder = models_dir(args.models)
    asr = FasterWhisperAsr(args.whisper, device="cpu", compute_type="int8", download_root=str(folder / "whisper"),
                           local_files_only=whisper_present(folder, args.whisper), revision=WHISPER_REVISIONS.get(args.whisper))
    for name in ("en_GB-alan-medium", "en_US-lessac-medium"):
        voice = PiperVoice(folder / f"{name}.onnx")
        for line in args.lines:
            t = asr.transcribe(voice.audio(line), final=True)
            kind = "backchannel" if BACKCHANNEL.match(t.text.strip()) else "words"
            print(f"{name:22s} {line!r:40s} -> {t.text.strip()!r:40s} {kind:12s} confidence {t.confidence:.2f}", flush=True)
    return 0


def replay(args: argparse.Namespace) -> int:
    from . import replay as rp

    if args.action == "build":
        pages = rp.build(args.out, args.data, args.results)
        print(f"wrote {len(pages)} pages to {args.out}/")
    elif args.action == "snapshot":
        print(f"wrote {rp.snapshot(args.db, args.data)}")
    else:
        if not args.lines:
            raise SystemExit("replay record-typed: give the caller's lines, e.g. \"Where is my order? It's 4471.\" \"No.\" keypad:4472")
        print(f"stored call {asyncio.run(rp.record_typed(args.lines, args.db))} in {args.db}")
    return 0


def build(args: argparse.Namespace):
    """The server `serve` runs, and what it says about itself. In public mode the provider keys are first taken out of
    the environment, the speech models must load (no tone voice for visitors), and the call log is not opened."""
    from . import models
    from .runtime import resolve
    from .server import app
    from .store import Store

    desk = None
    if args.public:
        from .public import PublicDesk, strip_provider_keys

        removed = strip_provider_keys()
        if removed:
            print(f"public mode: removed {', '.join(sorted(removed))} from the environment; no key of the server's is used", flush=True)
        args.llm = None
        if args.denoise != "off":
            print("public mode: noise suppression is ignored; it is for a desk you run yourself", flush=True)
            args.denoise = "off"
        if args.engines == "auto":
            args.engines = "local"
        desk = PublicDesk(trusted_proxies=os.environ.get("VOICE_DESK_TRUSTED_PROXIES") or PublicDesk.trusted_proxies,
                          origins=tuple(o.strip() for o in (os.environ.get("VOICE_DESK_ORIGINS") or "").split(",") if o.strip()))
    folder = models_dir(args.models)
    fetch_problems: list[str] = []
    if args.fetch_models and args.engines != "standin":
        print(f"fetching any missing speech models into {folder} ...", flush=True)
        fetch_problems = models.fetch(folder, args.whisper, log=lambda line: print("  " + line, flush=True))
        for p in fetch_problems:
            print(f"  problem: {p}", flush=True)
    setup = resolve(args.engines, folder, args.whisper, args.turn, args.llm, args.model_delay, args.effort, threads=args.threads,
                    denoise=args.denoise)
    if fetch_problems and setup.describe()["engines"]["standin"]:
        first = fetch_problems[0].split("\n")[0]
        more = f" (and {len(fetch_problems) - 1} more)" if len(fetch_problems) > 1 else ""
        setup.notes.append(f"Downloading the speech models at start failed: {first}{more}.")
    config = setup.describe()
    settings, config["privacy"] = privacy_settings(args)
    shared = None
    if args.mcp_config and args.public:
        print("public mode: the MCP config is ignored; MCP tools are for a desk you run yourself", flush=True)
    elif args.mcp_config:
        from .desk import Desk
        from .mcp import McpConfigError, McpTools

        try:
            hub = McpTools.start(args.mcp_config)
        except McpConfigError as exc:
            raise SystemExit(f"--mcp-config: {exc}") from None
        except ImportError:
            raise SystemExit("--mcp-config needs the MCP SDK: uv sync --extra mcp") from None
        shared = Desk(extra=hub)
        config["mcp"] = {"tools": hub.describe(), "servers": sorted(hub.servers)}
    store = Store() if desk is not None else Store(args.db)  # public: nothing is written; each call has its own, in memory
    if desk is not None:
        desk.consent_line = settings.consent_line
    elif settings.retention_days:
        store.purge(settings.retention_days)  # and again as each call comes in (server.app)
    api = app(setup.make_engines, setup.make_agent, store, settings=None if desk is not None else settings, config=config,
              public=desk, desk=shared)
    api.state.mcp = shared.extra if shared is not None else None
    if desk is not None:
        config = {**config, "agent": {"label": "rule-based stand-in, or Claude on the visitor's own key", "standin": True,
                                      "reason": "Public mode."}, "public": desk.describe()}
    return api, config


def close(api) -> None:
    """Stop what the server started besides itself: the MCP servers."""
    hub = getattr(api.state, "mcp", None)
    if hub is not None:
        hub.close()
        api.state.mcp = None


def privacy_settings(args: argparse.Namespace):
    """The call settings for masking, retention and the consent line, and what /api/config says of them. Public mode
    always masks and keeps nothing (each call has its own store, in memory)."""
    from .call import Settings
    from .privacy import consent_line

    mask = True if args.public else args.mask
    retention = None if args.public else args.retention_days
    asked = (args.consent or "").strip()
    line = None
    if asked and asked.lower() not in ("off", "0", "no", "false"):
        line = consent_line(mask, retention, public=args.public) if asked.lower() in ("on", "1", "yes", "true") else asked
    return (Settings(mask=mask, retention_days=retention, consent_line=line),
            {"masked": mask, "retention_days": retention, "consent_line": line})


def serve(args: argparse.Namespace) -> int:
    import uvicorn

    if args.public:  # every line printed from here on is masked for keys, tracebacks included
        from .public import RedactingStream

        sys.stdout, sys.stderr = RedactingStream(sys.stdout), RedactingStream(sys.stderr)
    api, config = build(args)
    shown = "127.0.0.1" if args.host in ("0.0.0.0", "::") else args.host
    print(f"call console on http://{shown}:{args.port}/  (listening on {args.host}:{args.port})", flush=True)
    print(f"  speech: {config['engines']['reason']}", flush=True)
    print(f"  agent:  {config['agent']['reason']}" + (f" Effort: {config['agent'].get('effort')}." if config["agent"].get("effort") else ""), flush=True)
    for note in config["notes"]:
        print(f"  note:   {note}", flush=True)
    if config.get("mcp"):
        tools = config["mcp"]["tools"]
        asks = sum(1 for t in tools if not t["read_only"])
        print(f"  mcp:    {len(tools)} tools from {', '.join(config['mcp']['servers'])}; {asks} need the caller's yes", flush=True)
    if args.public:
        limits = config["public"]["limits"]
        print(f"  public: one call at a time, {limits['max_call_s']:.0f} s each, {limits['calls_per_hour']} an hour per address; "
              "nothing kept", flush=True)
    # In public mode the proxy's headers are read by the app itself (server.app), and a WebSocket message is small.
    public = {"access_log": False, "proxy_headers": False, "server_header": False, "ws_max_size": 65_536} if args.public else {}
    try:
        uvicorn.run(api, host=args.host, port=args.port, log_level="warning", **public)
    finally:
        close(api)
    return 0


def dial(args: argparse.Namespace) -> int:
    from . import dial as dl
    from .harness import PiperVoice

    voice = PiperVoice(args.voice or models_dir(None) / "en_GB-alan-medium.onnx")
    key = os.environ.get("VOICE_DESK_DIAL_KEY") if args.model else None
    if args.model and not key:
        raise SystemExit("dial --model: set VOICE_DESK_DIAL_KEY to the key the caller brings")
    calls = []
    for n in range(args.calls):
        result = asyncio.run(dl.call(args.url, voice, key=key, model=args.model, cap_usd=args.cap, origin=args.origin))
        calls.append(result)
        if result.get("refused"):
            print(f"call {n + 1}: refused: {result['refused']['message']}", flush=True)
            break
        print(f"call {n + 1}: first audio {result['first_audio_ms']} ms, ended {result['ended']}, {result['length_s']} s"
              + (f", spent ${result['spend']['usd']:.5f}" if result.get("spend") else ""), flush=True)
    summary = dl.summarise(calls)
    print(json.dumps(summary, indent=2))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"summary": summary, "calls": calls}, indent=2), encoding="utf-8")
        print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
