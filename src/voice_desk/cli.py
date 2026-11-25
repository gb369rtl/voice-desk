"""voice-desk: the call console, the test calls, and the speech models.

    voice-desk serve [--engines standin|local] [--llm provider:model] [--port 8030]
    voice-desk measure [--calls tests/calls.yaml] [--out results/] [--model-delay 0.4] [--turn silence+text|silence|smart-turn]
    voice-desk models list|fetch       the speech models' files, sizes and sources (fetch downloads them into models/)

`--engines standin` (the default) needs no model files: loudness for voice detection,
typed text for what the caller said, and a tone for the agent's voice. `--engines local`
uses Silero VAD, faster-whisper and Piper from models/. The agent is the rule-based
stand-in unless `--llm` names a model; its key comes from the environment.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import sys
from pathlib import Path

MODELS = Path("models")
MODEL_FILES = {
    "silero_vad.onnx": ("https://github.com/snakers4/silero-vad/raw/master/src/silero_vad/data/silero_vad.onnx", "about 2 MB", "MIT"),
    "smart-turn-v3.onnx": ("https://huggingface.co/pipecat-ai/smart-turn-v3/resolve/main/smart-turn-v3.2-cpu.onnx", "about 8 MB", "BSD-2-Clause"),
    "en_US-lessac-medium.onnx": ("https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/lessac/medium/en_US-lessac-medium.onnx",
                                 "about 63 MB", "voice: see its model card"),
    "en_US-lessac-medium.onnx.json": ("https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/lessac/medium/en_US-lessac-medium.onnx.json",
                                      "about 5 KB", "voice: see its model card"),
    # A second voice, for the simulated caller in the test calls, so caller and agent do not share a voice.
    "en_GB-alan-medium.onnx": ("https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_GB/alan/medium/en_GB-alan-medium.onnx",
                               "about 63 MB", "voice: see its model card"),
    "en_GB-alan-medium.onnx.json": ("https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_GB/alan/medium/en_GB-alan-medium.onnx.json",
                                    "about 5 KB", "voice: see its model card"),
}
WHISPER = "small.en"  # faster-whisper downloads it into models/whisper on first use (about 480 MB)


def local_engines(turn: str = "silence+text"):
    from .call import Engines
    from .engines.asr import FasterWhisperAsr
    from .engines.tts import PiperTts
    from .engines.vad import SileroVad

    missing = [f for f in ("silero_vad.onnx", "en_US-lessac-medium.onnx") if not (MODELS / f).exists()]
    if missing:
        raise SystemExit(f"missing model files in models/: {', '.join(missing)}. See `voice-desk models list`.")
    asr = FasterWhisperAsr(WHISPER, download_root=str(MODELS / "whisper"))
    return lambda: Engines(SileroVad(MODELS / "silero_vad.onnx"), asr, PiperTts(MODELS / "en_US-lessac-medium.onnx"), make_turn(turn)())


def make_turn(name: str):
    from .engines.turn import SilencePolicy, SilenceTextPolicy, SmartTurnPolicy

    if name == "silence":
        return lambda: SilencePolicy(600)
    if name == "smart-turn":
        return lambda: SmartTurnPolicy(MODELS / "smart-turn-v3.onnx")
    return lambda: SilenceTextPolicy()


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
    if args.engines == "local":
        engines = local_engines(args.turn, args.whisper, MODELS)
        voice = PiperVoice(MODELS / "en_GB-alan-medium.onnx")  # the caller speaks with a second Piper voice
    else:
        engines, voice = scripted_engines(args.tts_delay, make_turn(args.turn)), None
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
    s.add_argument("--engines", choices=("standin", "local"), default="standin")
    s.add_argument("--turn", choices=("silence+text", "silence", "smart-turn"), default="silence+text")
    s.add_argument("--llm", help="provider:model for the agent (default: the rule-based stand-in)")
    s.add_argument("--model-delay", type=float, default=0.0, help="the stand-in agent's time to first text, in seconds")
    s.add_argument("--port", type=int, default=8030)
    s.add_argument("--db", default="data/calls.db")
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
    m.add_argument("--whisper", default="base.en", help="the faster-whisper model for --engines local")
    md = sub.add_parser("models", help="list or fetch the speech model files")
    md.add_argument("action", choices=("list", "fetch"))
    args = p.parse_args(argv)

    if args.command == "serve":
        import uvicorn

        from .server import app, default_agent, standin_engines
        from .store import Store

        engines = local_engines(args.turn) if args.engines == "local" else standin_engines
        print(f"call console on http://127.0.0.1:{args.port}/  (engines: {args.engines}; agent: {args.llm or 'rule-based stand-in'})")
        uvicorn.run(app(engines, default_agent(args.llm, args.model_delay), Store(args.db)), host="127.0.0.1", port=args.port, log_level="warning")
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
    elif args.command == "models":
        for name, (url, size, licence) in MODEL_FILES.items():
            print(f"{name:32} {size:>12}  {licence:28} {url}")
        print(f"{'whisper ' + WHISPER:32} {'about 480 MB':>12}  {'MIT':28} fetched by faster-whisper on first use, into models/whisper")
        if args.action == "fetch":
            import urllib.request

            MODELS.mkdir(exist_ok=True)
            for name, (url, _, _) in MODEL_FILES.items():
                target = MODELS / name
                if not target.exists():
                    print(f"fetching {name} ...", flush=True)
                    urllib.request.urlretrieve(url, target)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
