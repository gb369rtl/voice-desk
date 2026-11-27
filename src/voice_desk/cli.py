"""voice-desk: the call console, the test calls, and the speech models.

    voice-desk serve [--host 127.0.0.1] [--port 8030] [--engines auto|standin|local] [--llm provider:model] [--fetch-models]
    voice-desk measure [--engines standin|local] [--turn silence+text|silence|smart-turn] [--model-delay 0.4] [--out results/]
    voice-desk models list|fetch       the speech models' files, sizes, sources and whether they are here
    voice-desk hear "uh-huh" "no"      what Whisper writes for each line in the caller voices, and whether it is a backchannel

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
import statistics
import sys
from pathlib import Path

from .models import WHISPER, models_dir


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
    return {
        "calls": len(results), "turns_timed": len(ttfa),
        "ttfa_ms": {"median": statistics.median(ttfa) if ttfa else None, "p95": _pct(ttfa, 0.95), "max": max(ttfa) if ttfa else None},
        "interrupt_to_silence_ms": {"n": len(interrupt), "median": statistics.median(interrupt) if interrupt else None,
                                    "p95": _pct(interrupt, 0.95), "max": max(interrupt) if interrupt else None},
        "missed_barge_ins": sum(r["missed_barge_ins"] for r in results),
        "false_stops": sum(r["false_stops"] for r in results),
        "false_pauses": sum(r["false_pauses"] for r in results),
        "false_interruptions_resumed": sum(r["false_interruptions_resumed"] for r in results),
        "false_cutoffs": sum(r["false_cutoffs"] for r in results),
        "numbers_misheard": sum(r["numbers_misheard"] for r in results),
        "wrong_numbers_acted_on": sum(r["wrong_numbers_acted_on"] for r in results),
        "completed": sum(1 for r in results if r["completed"]),
    }


async def _measure(args: argparse.Namespace) -> dict:
    from .harness import PiperVoice, load_calls, local_engines, policy_agent, run_call, scripted_engines
    from .store import Store

    store = Store(args.db)
    models = models_dir(args.models)
    if args.engines == "local":
        engines = local_engines(args.turn, args.whisper, models)
        voice = PiperVoice(models / "en_GB-alan-medium.onnx")  # the caller speaks with a second Piper voice
    else:
        engines, voice = scripted_engines(args.tts_delay, make_turn(args.turn, models)), None
    calls = load_calls(args.calls)
    if args.only:
        calls = [c for c in calls if c.name in args.only.split(",")]
    results = []
    for call in calls:
        print(f"  {call.name} ...", end="", flush=True)
        r = await run_call(call, policy_agent(args.model_delay), engines, store=store, voice=voice)
        print(f" first audio {r['ttfa_ms']} ms, interruptions {r['interrupt_ms']} ms, completed {r['completed']}", flush=True)
        results.append(r)
    return {"summary": summarise(results), "calls": results}


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(prog="voice-desk", description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="command", required=True)
    s = sub.add_parser("serve", help="the call console and its WebSocket")
    s.add_argument("--host", default=_env("HOST", "127.0.0.1"), help="the address to listen on (default 127.0.0.1; there is no login)")
    s.add_argument("--port", type=int, default=int(_env("PORT", 8030)))
    s.add_argument("--engines", choices=("auto", "standin", "local"), default=_env("ENGINES", "auto"),
                   help="auto: the speech models if they are here, stand-ins if not")
    s.add_argument("--turn", choices=("silence+text", "silence", "smart-turn"), default=_env("TURN", "silence+text"))
    s.add_argument("--llm", default=_env("LLM"), help="provider:model for the agent; its key comes from the environment")
    s.add_argument("--whisper", default=_env("WHISPER", WHISPER), help="the faster-whisper model for the real engines")
    s.add_argument("--models", default=None, help="the folder of speech models (default models/, or VOICE_DESK_MODELS)")
    s.add_argument("--fetch-models", action="store_true", default=_env("FETCH_MODELS", "0") not in ("0", "false", "no"),
                   help="download any missing speech models before starting; if that fails, start with the stand-ins")
    s.add_argument("--model-delay", type=float, default=0.0, help="the stand-in agent's time to first text, in seconds")
    s.add_argument("--db", default=_env("DB", "data/calls.db"))
    m = sub.add_parser("measure", help="run the scripted test calls in real time and write the results")
    m.add_argument("--calls", default=str(Path(__file__).with_name("calls.yaml")))
    m.add_argument("--only", help="comma-separated call names")
    m.add_argument("--out", type=Path, default=Path("results"))
    m.add_argument("--db", default="data/calls.db")
    m.add_argument("--model-delay", type=float, default=0.4, help="the stand-in agent's time to first text, in seconds")
    m.add_argument("--tts-delay", type=float, default=0.0, help="the stand-in voice's synthesis delay, in ms")
    m.add_argument("--turn", choices=("silence+text", "silence", "smart-turn"), default="silence+text")
    m.add_argument("--engines", choices=("standin", "local"), default="standin",
                   help="local: Silero VAD, faster-whisper on the CPU, Piper, and a Piper voice for the caller (models/ must be fetched)")
    m.add_argument("--whisper", default=WHISPER, help="the faster-whisper model for --engines local")
    m.add_argument("--models", default=None, help="the folder of speech models (default models/, or VOICE_DESK_MODELS)")
    md = sub.add_parser("models", help="list or fetch the speech model files")
    md.add_argument("action", choices=("list", "fetch"))
    md.add_argument("--models", default=None, help="the folder of speech models (default models/, or VOICE_DESK_MODELS)")
    md.add_argument("--whisper", default=_env("WHISPER", WHISPER), help="the faster-whisper model to fetch")
    h = sub.add_parser("hear", help="say each line in the Piper caller voices and print what Whisper writes (offline)")
    h.add_argument("lines", nargs="+")
    h.add_argument("--models", default=None, help="the folder of speech models (default models/, or VOICE_DESK_MODELS)")
    h.add_argument("--whisper", default=_env("WHISPER", WHISPER), help="the faster-whisper model")
    args = p.parse_args(argv)

    if args.command == "serve":
        return serve(args)
    elif args.command == "measure":
        from .measure_info import describe

        result = asyncio.run(_measure(args))
        result["settings"] = {"model_delay_s": args.model_delay, "tts_delay_ms": args.tts_delay, "turn": args.turn, "engines": args.engines,
                              "described": ("Silero VAD, faster-whisper " + args.whisper + " (CPU, int8), Piper en_US-lessac-medium; the caller is Piper "
                                            "en_GB-alan-medium" if args.engines == "local" else "stand-in: loudness VAD, scripted recogniser, tone voice")
                                           + "; the rule-based agent"}
        result["machine"] = describe()
        args.out.mkdir(parents=True, exist_ok=True)
        path = args.out / f"calls-{args.engines}-{args.turn.replace('+', '-')}-{int(args.model_delay * 1000)}ms.json"
        path.write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(json.dumps(result["summary"], indent=2))
        print(f"wrote {path}")
    elif args.command == "hear":
        return hear(args)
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
    from .models import whisper_present

    folder = models_dir(args.models)
    asr = FasterWhisperAsr(args.whisper, device="cpu", compute_type="int8", download_root=str(folder / "whisper"),
                           local_files_only=whisper_present(folder, args.whisper))
    for name in ("en_GB-alan-medium", "en_US-lessac-medium"):
        voice = PiperVoice(folder / f"{name}.onnx")
        for line in args.lines:
            t = asr.transcribe(voice.audio(line), final=True)
            kind = "backchannel" if BACKCHANNEL.match(t.text.strip()) else "words"
            print(f"{name:22s} {line!r:40s} -> {t.text.strip()!r:40s} {kind:12s} confidence {t.confidence:.2f}", flush=True)
    return 0


def serve(args: argparse.Namespace) -> int:
    import uvicorn

    from . import models
    from .runtime import resolve
    from .server import app
    from .store import Store

    folder = models_dir(args.models)
    fetch_problems: list[str] = []
    if args.fetch_models and args.engines != "standin":
        print(f"fetching any missing speech models into {folder} ...", flush=True)
        fetch_problems = models.fetch(folder, args.whisper, log=lambda line: print("  " + line, flush=True))
        for p in fetch_problems:
            print(f"  problem: {p}", flush=True)
    setup = resolve(args.engines, folder, args.whisper, args.turn, args.llm, args.model_delay)
    if fetch_problems and setup.describe()["engines"]["standin"]:
        first = fetch_problems[0].split("\n")[0]
        more = f" (and {len(fetch_problems) - 1} more)" if len(fetch_problems) > 1 else ""
        setup.notes.append(f"Downloading the speech models at start failed: {first}{more}.")
    config = setup.describe()
    shown = "127.0.0.1" if args.host in ("0.0.0.0", "::") else args.host
    print(f"call console on http://{shown}:{args.port}/  (listening on {args.host}:{args.port})", flush=True)
    print(f"  speech: {config['engines']['reason']}", flush=True)
    print(f"  agent:  {config['agent']['reason']}", flush=True)
    for note in config["notes"]:
        print(f"  note:   {note}", flush=True)
    api = app(setup.make_engines, setup.make_agent, Store(args.db), config=config)
    uvicorn.run(api, host=args.host, port=args.port, log_level="warning")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
