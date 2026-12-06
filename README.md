# Voice Desk

A phone-style voice agent for a shop's customer desk, every stage my own code. The caller talks in the browser; the agent transcribes them as they speak (Whisper run again over the growing audio, since it is not a streaming model), decides when they have finished, reads any order number back before it looks it up, answers sentence by sentence in speech, and stops the moment the caller talks over it, remembering only the part they heard. The console ("On Air") runs a live call from the microphone and keeps a log of every call, turn by turn, with the time each stage took. It runs on local models (Silero VAD, faster-whisper, Piper) or, with nothing downloaded, on stand-ins that say they are stand-ins; the agent is a rule-based stand-in until a model key is set.

See it: https://gb369rtl.github.io/voice-desk/ (recorded runs, replayed). Try it live: https://voice-desk.geetam.dev/ (it shares one small server with four other demos, so the first visit can take up to about a minute while it starts, or say the server is busy); anyone can call it from the browser with no key (the rule-based stand-in on the real speech engines) or with their own Anthropic key ([Hosting it publicly](#hosting-it-publicly)).

![The On Air console during a call: a read-back answered "No.", the agent offering the keypad, the order number keyed in, the answer cut off with its unheard part struck through, and the hand-off to a person with its record](docs/console.png)

| The call log: a handed-off call, its record above the transcript | The console on a phone: typing, the keypad, the log |
|---|---|
| ![The call log with a handed-off call open: why, the caller, what was confirmed and what not to use, what they said and what the agent did](docs/call-log.png) | ![The On Air console on a 390 px wide phone, at the keypad](docs/console-phone.png) |

The design is in [DESIGN.md](DESIGN.md). Measured results are in [RESULTS.md](RESULTS.md). Departures from the design, with the reasons, are [at the end](#departures-from-the-design).

## The problem

People phoning a support line that an AI voice agent answers mostly complain of three things: it mishears them, it is hard to get past it to a person, and once they reach one they start again. 87% of customers say a company using AI for service must give them a way to a person ([Gartner, 2026-08](https://www.gartner.com/en/newsroom/press-releases/2026-08-04-gartner-survey-finds-87-percent-of-customers-say-companies-using-genai-for-customer-service-must-provide-access-to-a-human-agent0)), and 83% still have to repeat themselves after a transfer ([Five9, 2026-06](https://www.five9.com/news/news-releases/new-five9-research-ai-adoption-cx-hits-92-consumer-trust-still-depends-human)). Underneath is recognition: across 45 speech recognisers, letter-and-digit strings came out exactly right 53% of the time, and person names 44% even for the best five ([Hume, 2026-11](https://www.hume.ai/blog/asr-entity-accuracy-benchmark), a vendor-run benchmark).

| What users run into | Evidence | What voice-desk does | Proof |
|---|---|---|---|
| Numbers and names misheard, then acted on | Alphanumerics 53% exact across 45 recognisers; names 43.7% for the best five ([Hume](https://www.hume.ai/blog/asr-entity-accuracy-benchmark)) | Every spoken order number, and a booking's name and date, is read back, and the lookup does not run until the caller confirms: a rule in code, not in the prompt. Only a clear yes confirms ("It is not." used to). A "no" brings the keypad, as does a number failing twice; a keyed number is exact | [`test_parts.py`](tests/test_parts.py), [`test_readback_no.py`](tests/test_readback_no.py), [`test_keypad.py`](tests/test_keypad.py); RESULTS: 0 wrong numbers acted on in both runs |
| Cut off at a pause, or talked over with no way to stop the agent | Most full-duplex models took the turn at a pause 93-99% of the time ([Full-Duplex-Bench](https://arxiv.org/abs/2503.04721)); a builder "ended up intentionally um-ing" ([HN](https://news.ycombinator.com/item?id=47224295)) | End of turn waits 550 ms, or 1,400 ms when the words trail off; a turn ended too early is undone and reopened. 200 ms of the caller's speech pauses the answer, and the history keeps only what was heard | [RESULTS](RESULTS.md#run-2-real-speech-engines-2026-11-25): 0 false cut-offs, including a 900 ms pause; interruption to silence 193 ms median, 0 of 8 missed |
| The agent stopped by its own echo or by an "uh-huh" | An agent that "will say the first few words but then cut itself off" ([livekit/agents-js #1009](https://github.com/livekit/agents-js/issues/1009), 2026) | A double-talk check against the level being played, and against the loudest of the last half second, since an echo comes back late; "uh-huh", "mm-hm", "mhm", "aha", "yeah", "right" resume the answer, and "no", "wait" still stop it | [RESULTS](RESULTS.md#what-the-test-calls-found-and-what-changed): echo pauses 61 and 45 a call became 0 on the stand-ins; on the real engines the echo stopped the greeting in 7 of 8 echo calls on 2026-11-27, and after the fix of 2026-11-28 it stopped nothing in 8 echo calls, with 0 false stops in the twenty ([RESULTS](RESULTS.md#the-echo-that-stopped-the-greeting-found-and-fixed-2026-11-28)); [`test_echo.py`](tests/test_echo.py) runs the echo calls through the real engines and [`test_backchannel.py`](tests/test_backchannel.py) the words through Whisper; the "aha" fix is not re-measured |
| No way through to a person, then repeating everything | 87% say a route to a person is a must ([Gartner](https://www.gartner.com/en/newsroom/press-releases/2026-08-04-gartner-survey-finds-87-percent-of-customers-say-companies-using-genai-for-customer-service-must-provide-access-to-a-human-agent0)); 83% repeat themselves after a transfer ([Five9](https://www.five9.com/news/news-releases/new-five9-research-ai-adoption-cx-hits-92-consumer-trust-still-depends-human)) | Asking for a person, saying yes to the offer of one, or 0 then # on the keypad hands off in code at any point, before the model is asked. The hand-off carries a record: why, who, everything the caller said, what they confirmed and what was wrong, what the agent found | [`test_handoff.py`](tests/test_handoff.py) |
| Told it is booked when nothing was written, or booked twice | "The worst failure on a phone line is a caller who thinks they have an appointment and does not"; a caller who rang back an hour later got a second booking ([Goracke, 2026-11](https://dev.to/haydengoracke/what-broke-when-i-put-an-ai-voice-agent-on-real-phone-lines-f4b), a builder); OpenAI's voice model told callers an action was happening while the backend never ran ([livekit/agents #7551](https://github.com/livekit/agents/issues/7551), 2026-09) | Every sentence the model writes is checked in code before it is spoken: one saying something was booked, cancelled, changed or sent is spoken only if a tool result in this turn backs it, and is otherwise replaced with what is true ("I haven't booked it yet.") and counted as a claim blocked. A booking or a cancellation is read back and runs only after the caller's yes; the slot is held for that call in between and checked again before the write; each write carries an idempotency key, so a retry, a second yes or a callback finds it done instead of doing it twice | [`test_claims.py`](tests/test_claims.py): scripted models that claim actions no tool ran, a lost reply retried, a second yes, a callback, a slot two callers want; "Claims blocked" in each call's log ([below](#bookings-and-no-action-claimed-without-a-tool-result)) |
| A call log full of names and numbers, kept for ever | Retell redacts PII "when possible" and advises spot-checks ([Retell](https://www.retellai.com/learn/hipaa-compliance-for-ai-phone-agents-what-healthcare-teams-need-to-know)); Vapi users write their own redaction middleware ([Vapi support](https://support.vapi.ai/t/33359953/building-a-phi-redaction-middleware-for-vapi-feedback-wanted)); 9 to 12 US states need every party's consent to record, by vendor guides' counts ([Thoughtly](https://thoughtly.com/blog/call-recording-consent-ai-voice-agents-state-guide)) | The stored call log masks names, phone numbers, emails, card-like and ID numbers by default (public mode always), while the call itself hears them; calls can be deleted after N days, or as soon as they end; an optional line in the greeting says what is kept | [`test_privacy.py`](tests/test_privacy.py) ([Privacy](#privacy-what-the-call-log-keeps-and-for-how-long)) |
| No voice front-end asks before a risky action | The open voice front-ends to coding agents are dictation only or not interruptible (VoiceMode #312: barge-in is "table stakes"), and none found advertises confirming risky actions ([voicemode #312](https://github.com/mbailey/voicemode/issues/312)); OpenAI's full-duplex voice is in Codex only ([VentureBeat](https://venturebeat.com/ai/agentic-coding-goes-hands-free-as-openai-brings-gpt-lives-full-duplex-voice-control-to-codex-and-chatgpt-on-the-desktop/)) | Any MCP server's tools become the agent's; a tool not marked read-only is read back and runs only after the caller's yes, once, with the claim check and barge-in as for the desk's own tools | [`test_mcp.py`](tests/test_mcp.py), against a small calendar MCP server over stdio ([Use it with your own AI tool](#use-it-with-your-own-ai-tool)) |
| Locked to one vendor's model, or to a cloud for the good parts | Swapping providers "always looked like an R&D project"; a cascade with a cheap model was about 10x cheaper per minute ([HN 49332751](https://news.ycombinator.com/item?id=49332751)); "best local speech-to-speech setup?" drew 265 points ([HN 46731068](https://news.ycombinator.com/item?id=46731068)) | Any provider by one setting, and `local:<model>` for a model on your own machine with no key and no API cost; with the local speech engines the whole desk runs offline, and the rules in code hold whichever model answers | [`test_local.py`](tests/test_local.py), on a fake local server; its time to first audio is not measured yet ([A local model](#a-local-model-no-api-cost)) |
| Tests pass on hand-made input and fail at the caller's ear | "Tests passed, production failed" ([Goracke](https://dev.to/haydengoracke/what-broke-when-i-put-an-ai-voice-agent-on-real-phone-lines-f4b)); text-only tests "not enough", real-API tests flaky, and a wish for a loop a coding agent can run itself ([Cekura Launch HN](https://news.ycombinator.com/item?id=47232903)) | `voice-desk gate` checks the twenty test calls' failure counts taken at the simulated caller's ear (false stops, echo false stops, false cut-offs, missed barge-ins, wrong numbers acted on, claims blocked, calls completed) and the claim check against thresholds, writes JUnit and exits 1 on a regression; CI runs it | [`test_gate.py`](tests/test_gate.py); over the recorded runs it fails the four from before the echo fix (18 to 32 false stops each) and passes the four after ([RESULTS](RESULTS.md#the-gate-over-the-recorded-runs)) ([A regression gate](#a-regression-gate-for-ci)) |
| Made-up policies and confident wrong answers | 79-90% of voice-agent task failures come from the agent's behaviour ([τ-Voice](https://arxiv.org/abs/2603.13686)); Air Canada was held to its chatbot's invented refund policy (2024, chat) | A policy answer comes only from a help article holding more than half of the question's own words; with none, the agent says it does not know and offers a person | [`test_articles.py`](tests/test_articles.py); with Claude Haiku 5.5 and Opus 5.5 the twenty test calls completed 19 or 20 times in 20, and Opus handed a request the desk cannot do to a person ([RESULTS](RESULTS.md#run-3-the-linux-server-alone-on-the-machine-with-real-models-2026-11-27)); whether a model's answers stay within the articles is not scored yet |
| Slow answers and dead air | Hosted platforms measured at the caller: 1.3-1.7 s median ([Openbenchmarks via Telnyx](https://telnyx.com/resources/voice-ai-agents-compared-latency), a competitor's report) | Every stage streams; speech goes out sentence by sentence; a bridge line covers a lookup; "Are you still there?" after 8 s. Timed at the caller's ear, not the server | [RESULTS](RESULTS.md#run-3-the-linux-server-alone-on-the-machine-with-real-models-2026-11-27): with Claude Haiku 5.5, 1,364 ms median and 2,005 ms p95 on stand-in speech, 1,377 / 2,272 ms on the real speech engines; with Opus 5.5, 1,504 / 2,496 ms; no network or phone line in these |
| Not told it is an AI | 71% want to know ([Five9](https://www.five9.com/news/news-releases/new-five9-research-ai-adoption-cx-hits-92-consumer-trust-still-depends-human)); California AB 1609 requires it from 2027-01-01 ([HLC](https://www.hlc.com/en/publications/california-imposes-new-human-requirements-for-ai-customer-service)) | The greeting says "I'm an AI assistant"; if the caller cuts in first, the next answer says it | [`test_disclosure.py`](tests/test_disclosure.py) |

### Not solved yet

- **A real phone line and a real transfer.** There is no telephony: calls come from the browser, and a hand-off bridges no call; its record goes to the desk's back end. AB 1609 also asks covered businesses to connect within 15 minutes or call back. It would take a SIP or Twilio media-stream gateway at 8 kHz, re-measuring recognition and turn-taking on telephone audio, and a contact-centre queue that receives the record.
- **Names.** The keypad helps with order numbers, not names. A "spell it" path was tried offline and was not reliable: Whisper `base.en` got 7 of 12 spelled-out names right, and heard "O, K" as "Okay" for both voices ([RESULTS](RESULTS.md#offline-checks-of-the-recogniser-2026-11-27)). It would take biasing the recogniser towards the names on that day's bookings, a stronger recogniser, or a booking reference the caller can key in.
- **Letters in identifiers.** Order numbers are digits only, and the keypad cannot enter letters, so alphanumeric IDs, postcodes and email addresses are not handled.
- **The echo on a real line.** The agent's own echo stopped its greeting in 7 of 8 echo calls on 2026-11-27. The cause is found and fixed: in the 8 echo calls run on the real engines after the fix, the echo stopped nothing ([RESULTS](RESULTS.md#the-echo-that-stopped-the-greeting-found-and-fixed-2026-11-28)). Those calls have one echo level and one delay (150 ms), and the check allows for an echo up to about 400 ms late. A real room, the browser's own echo cancellation and a longer delay, as some Bluetooth headsets have, are not measured; it would take calls recorded through a browser on real devices.
- **Backchannels outside the word list.** Whisper wrote a synthetic "mm-hmm" as "Amen." and "Mm-Him.", and those still stop the answer. It would take an audio model that tells a backchannel from an interruption, as LiveKit's adaptive mode does, and a re-measured run.
- **Accents, impaired speech, and other people talking.** Every test call is one synthetic voice. Street and white noise down to 5 dB under the caller are survived (RESULTS: 8 of 9 calls, as in a quiet room), but not people talking behind the caller or a television: with six talkers 10 dB under, the agent was stopped 30 times in nine calls and five completed; at 5 dB, none did. The only suppressor tried, DTLN, did not help ([Noise](#noise-tested-at-harsher-levels-and-an-opt-in-suppressor)). It would take a voice detector that knows whose voice is the caller's, an interruption model like LiveKit's adaptive mode, and recorded speakers and rooms across accents, with results per accent.
- **What a real model says, scored.** Claude Haiku 5.5 and Opus 5.5 have run the twenty test calls ([RESULTS](RESULTS.md#run-3-the-linux-server-alone-on-the-machine-with-real-models-2026-11-27)), which check completion, read-backs, interruptions and hand-off; whether their answers stay within the articles is not scored, and the agent's behaviour is the largest cause of failure in τ-Voice. Their 95th-percentile first audio, 2.0 to 2.5 seconds, is also still too slow for a call.
- **Other languages.** English only, by design.

The full evidence, with every source, is in [docs/user-problems.md](docs/user-problems.md).

## Quick start

### With Docker

```sh
docker compose up --build          # then open http://127.0.0.1:8030 and press "Start a call"
```

No key is needed. The speech models serving needs (Silero VAD, the Piper voice `en_US-lessac-medium` and faster-whisper `base.en`, about 210 MB) are in the image: the build fetches them and checks each against its SHA-256, so the container starts with the real engines in about two seconds and needs no network once built. `docker compose down` stops it; the `data` volume (the call log) is kept.

**Why the models are in the image.** Until 2026-11-30 the container fetched them on its first start, into a volume, so that a rebuild did not download them again and a machine with no network still got a console, on the stand-ins. For the [public desk](#hosting-it-publicly) that is the wrong way round: the shared server starts the container on a visitor's first request and stops it when idle, so a start must take seconds and download nothing. The build fetches them in a stage of its own that only `models.py` feeds, so a change to the code does not download them again either. The cost: the image is bigger (1.57 GB on amd64; its largest parts are the models, CTranslate2, PyAV, onnxruntime and Piper), and the build needs the network. The image is not published, so the model files, which come with their own licences (`voice-desk models list`), are not redistributed.

To use a model, pass its key from your shell: `ANTHROPIC_API_KEY=... docker compose up` (see [Configuration](#configuration)).

### With uv

Needs [uv](https://docs.astral.sh/uv/) (it installs Python 3.14 for you).

```sh
uv sync
uv run voice-desk serve            # then open http://127.0.0.1:8030 and press "Start a call"
```

Without the speech extra and the models, the server uses stand-in engines, and says so:

- **Voice detection:** loudness against an adaptive noise floor.
- **Speech to text:** what you type in the console stands in for what you said.
- **The agent's voice:** a voice-like tone. It is not speech.

The microphone still interrupts the agent, so barge-in works for real. The agent is the rule-based stand-in unless a model is configured. Try "Where is my order? It's 4471", answer the read-back with "yes", then talk over the answer.

### With real speech models and a real model

```sh
uv sync --extra speech             # onnxruntime, faster-whisper, Piper, Kokoro
uv run voice-desk models list      # the files, their sizes, licences and sources, and which are here
uv run voice-desk models fetch     # downloads what is missing into models/
uv run voice-desk serve            # finds them and uses them
ANTHROPIC_API_KEY=... uv run voice-desk serve    # and Claude Haiku 5.5 answers
uv run voice-desk hear "uh-huh" "no, wait"       # what Whisper writes for a line in the caller voices, offline
```

The local engines are:

- **Voice detection:** Silero VAD (MIT), over onnxruntime.
- **Speech to text:** faster-whisper `base.en` on the CPU, int8 (`--whisper` picks another size).
- **The agent's voice:** a Piper voice (Piper is GPL-3.0-or-later).
- **End of turn:** `--turn smart-turn` uses Pipecat's Smart Turn v3 audio model (BSD-2) with a silence fallback, in place of the default silence-plus-text rule.
- **The simulated caller's voice**, in the test calls only (not in the Docker image, and not in public mode): the Piper voice `en_GB-alan-medium`. Its upstream model card began on 2026-12-01 to read "All rights reserved ... Not licensed for commercial use" (the dataset is Mycroft's, and was before, under "See URL"), and the voice was retrained under the same name, which broke its hash check for a fresh `voice-desk models fetch`. Every model URL is now pinned to a commit, the voice's to the last one before the retrain, so the measured file is the one fetched. **Whether to keep this voice as the caller, or to replace it with a permissively licensed one and run the measured calls again, is the repository owner's decision**: it would change the caller in every measured number.

`--llm` (or `VOICE_DESK_LLM`) takes `provider:model` for Anthropic, OpenAI, Gemini or OpenRouter, and reads the key from the environment; `local:<model>` uses a model server on your own machine with no key ([A local model](#a-local-model-no-api-cost)). For the live voice loop I suggest Claude Haiku 5.5 rather than Opus 5.5. Measured on the twenty test calls ([RESULTS, Run 3](RESULTS.md#run-3-the-linux-server-alone-on-the-machine-with-real-models-2026-11-27)), first audio came 1,364 ms after the caller stopped with Haiku 5.5 and 1,504 ms with Opus 5.5 (medians, both at effort low), and 2,005 ms against 2,496 ms at the 95th percentile. Opus is not much slower in the typical turn, but its slow turns are slower, and a slow turn is what a caller notices. Opus fits off the critical path, for example writing the hand-off summary.

To run the twenty test calls, about ten minutes in real time:

```sh
uv run voice-desk measure                          # stand-ins; writes results/calls-standin-*.json
uv run --extra speech voice-desk measure --engines local    # the real engines, with a Piper voice as the caller
ANTHROPIC_API_KEY=... uv run voice-desk measure --llm anthropic:claude-haiku-5-5   # a real model in place of the rule-based agent
```

With `--llm` (or `VOICE_DESK_LLM`) the calls use that model, and the run stops at once if its key is not set rather than measure the stand-in. The summary then also gives the model's time to its first words (`llm_first_text_ms`).

Every call is stored in `data/calls.db`, and the console's call log shows each one, turn by turn.

## Configuration

Every `serve` flag also reads an environment variable; the flag wins. Keys are read only from the environment and are never shown, logged or stored.

| Variable | Flag | Default | What it sets |
|---|---|---|---|
| `ANTHROPIC_API_KEY` | | empty | With no model named, its presence alone makes Claude Haiku 5.5 the agent |
| `OPENAI_API_KEY`, `GEMINI_API_KEY`, `OPENROUTER_API_KEY` | | empty | The key for a model named with that provider |
| `LOCAL_LLM_BASE_URL`, `LOCAL_LLM_API_KEY` | | `http://localhost:11434/v1` (Ollama), none | Where a `local:` model is served, and its key if the server asks for one |
| `COMPAT_LLM_BASE_URL`, `COMPAT_LLM_API_KEY` | | none | A `compat:` model's endpoint (required) and key |
| `VOICE_DESK_LLM` | `--llm` | empty | The agent's model as `provider:model`, e.g. `anthropic:claude-haiku-5-5`, `openai:<model id>`, `gemini:<model id>`, `openrouter:<vendor>/<model id>`, `local:<model>` for a server on your own machine ([A local model](#a-local-model-no-api-cost)), `compat:<model>` for any OpenAI-compatible endpoint. Named without its key, the stand-in answers and the console says which variable is missing |
| `VOICE_DESK_EFFORT` | `--effort` | `low` for a Claude model, none for others | How hard the model thinks before it writes: `low`, `medium`, `high`, `xhigh`, `max`, or `none` to send nothing and keep the provider's default. Claude Haiku 5.5 and Opus 5.5 always think first, and the caller waits for it, so the voice loop asks for `low`. `measure` reads it too |
| `VOICE_DESK_ENGINES` | `--engines` | `auto` | `auto`: the speech models if they are here, the stand-ins if not. `local`: the models or stop with what is missing. `standin`: always the stand-ins |
| `VOICE_DESK_TURN` | `--turn` | `silence+text` | End of turn: `silence+text`, `silence` or `smart-turn` |
| `VOICE_DESK_WHISPER` | `--whisper` | `base.en` | The faster-whisper model |
| `VOICE_DESK_MODELS` | `--models` | `models` (Docker: `/app/models`, in the image) | Where the speech models live |
| `VOICE_DESK_FETCH_MODELS` | `--fetch-models` | off | Download missing models before serving; on failure, serve with the stand-ins. The image has them |
| `VOICE_DESK_THREADS` | `--threads` | the container's CPU limit when under 4, else the libraries' own | CPU threads for Whisper and Piper. Under `--cpus 2` on a large machine they would otherwise start a thread per core |
| `PUBLIC_MODE` | `--public` | off | Public mode, for a shared server behind a TLS proxy: [Hosting it publicly](#hosting-it-publicly) |
| `VOICE_DESK_ANTHROPIC_URL` | | `https://api.anthropic.com` | Public mode: where a visitor's key is sent. Only for a test double of the API |
| `VOICE_DESK_TRUSTED_PROXIES` | | loopback and private networks | Public mode: the proxies whose `X-Forwarded-For` and `X-Forwarded-Proto` are believed |
| `VOICE_DESK_ORIGINS` | | none | Public mode: other page origins (comma-separated) allowed to open a call; the desk's own page always is |
| `VOICE_DESK_DB` | `--db` | `data/calls.db` (Docker: `/app/data/calls.db`) | The call log |
| `VOICE_DESK_MCP_CONFIG` | `--mcp-config` | empty | A JSON file of MCP servers whose tools the agent gets, each not marked read-only read back and run only after the caller's yes ([Use it with your own AI tool](#use-it-with-your-own-ai-tool)). Needs `uv sync --extra mcp`. Ignored in public mode |
| `VOICE_DESK_DENOISE` | `--denoise` | `off` | `dtln`: experimental noise suppression on the microphone before the voice detector and Whisper (24 ms later; real engines only). **Leave it off**: in the measured test calls it never helped, and was worse in the hardest settings ([Noise](#noise-tested-at-harsher-levels-and-an-opt-in-suppressor)). Ignored in public mode |
| `VOICE_DESK_MASK` | `--mask`, `--no-mask` | on | Names, phone numbers, emails, card and ID numbers masked in the stored call log ([Privacy](#privacy-what-the-call-log-keeps-and-for-how-long)). Always on in public mode |
| `VOICE_DESK_RETENTION_DAYS` | `--retention-days` | empty (keep) | Delete calls older than this many days, at start and as calls come in; `0` keeps nothing once a call ends. `voice-desk purge --older-than-days N` does it by hand |
| `VOICE_DESK_CONSENT` | `--consent` | empty (no line) | A line after the AI disclosure in the greeting: `on` for one built from the two settings above ("This call is transcribed and kept for 30 days, with names and numbers masked."), or the text to say |
| `VOICE_DESK_HOST` | `--host` | `127.0.0.1` (Docker: `0.0.0.0` inside the container) | The address the server listens on |
| `VOICE_DESK_PORT` | `--port` | `8030` | The port it listens on |
| `VOICE_DESK_HOST_PORT` | | `8030` | Docker only: the port on 127.0.0.1 the console is published on |
| | `--model-delay` | `0` | The stand-in agent's wait before its first text, in seconds |

[`.env.example`](.env.example) lists the variables. Which model does what:

| Role | No key | `ANTHROPIC_API_KEY` set | Another provider |
|---|---|---|---|
| The agent on the call: tools, answers, and the note it adds when it hands off (read-backs, the keypad offers and the hand-off record are code) | The rule-based stand-in | Claude Haiku 5.5, `claude-haiku-5-5`, at effort `low` | Name it in `VOICE_DESK_LLM` (`openai:`, `gemini:`, `openrouter:`) and set its key, or `local:<model>` for a model on your own machine with no key; there is no default model id for these |
| Claude Opus 5.5, `claude-opus-5-5` | Not used by default. `VOICE_DESK_LLM=anthropic:claude-opus-5-5` works, but see the note on Opus above | | |

There is no checker or judge model in this project: read-back is enforced in code, not by a second model. The console's "On this desk" panel, `/api/config` and `/healthz` say which engines and which agent are in use, and why.

## Running on a remote server

The browser gives a page the microphone only in a secure context: over https, or from `localhost`/`127.0.0.1`. The server binds to 127.0.0.1, and there is no login, so do not expose it publicly. To use it on a cloud machine, forward the port over SSH and open it locally:

```sh
ssh -L 8030:127.0.0.1:8030 user@host       # then open http://127.0.0.1:8030 on your own machine
```

Opened any other way over plain http, the console says why the microphone is unavailable and offers a typed call instead. To let other people call it, use public mode behind a proxy that ends TLS (next section).

## Hosting it publicly

`PUBLIC_MODE=1` (or `serve --public`) makes the desk fit to put on a shared server, behind a reverse proxy that ends TLS, for anyone with the link. A visitor opens the page over https, allows the microphone (or calls by typing, with the keypad beside it) and talks to the desk: the read-back before a lookup, barge-in, the hand-off, and every turn's timings, as on localhost.

| The live desk in public mode, mid-call: a read-back confirmed, the answer cut off by "Wait, how do returns work?", on the real speech engines in a container limited to 2 CPUs | On a phone, at the read-back |
|---|---|
| ![The console in public mode: the live band, "Who answers" with the stand-in chosen, the limits, the time left, and the call log with the read-back, a barge-in and the returns answer](docs/live-desk.png) | ![The console in public mode on a 390 px wide phone, during the read-back](docs/live-desk-phone.png) |

What public mode changes (all of it in [`public.py`](src/voice_desk/public.py), its limits in one `Limits`):

- **Who answers.** With no key, the rule-based stand-in on the real speech engines, and the page says so in its band, its "On this desk" panel and the agent strip. With the visitor's own Anthropic key, the Claude model they choose: Haiku 5.5 (the default, the fastest to its first words in [Run 3](RESULTS.md#run-3-the-linux-server-alone-on-the-machine-with-real-models-2026-11-27)), Sonnet 5.5 or Opus 5.5, at effort `low`. The server's own keys are never used: `ANTHROPIC_*` and the other providers' keys are removed from its environment at start.
- **The visitor's key.** One field, "Your Anthropic API key", with "Used only for this session, sent only to Anthropic, never stored or logged." The page keeps it in memory and sends it in the WebSocket's first message (or the `X-Anthropic-Key` header of "Check the key"), never in a URL. The server checks it with `GET /v1/models`, which costs nothing, before the call; holds it in memory for that call only; sends it to the Anthropic API and nowhere else; and drops it when the call ends. It is never written, logged or returned, and any `sk-ant-` string that reaches a log line is masked. Anthropic's errors are said in a sentence: an invalid key, no credit, rate limited, overloaded.
- **What it costs them.** Before the call, an estimate for the chosen model: the mean use of a model request in the twenty test calls of 2026-11-27 (about 1,260 input tokens, mostly cached, and 71 output tokens, from the budget gate's ledger) at the model's price, for a short call (4 requests) and a full three minutes (25). With Haiku 5.5 that is about $0.0003 and $0.002; one real call of five requests cost $0.00041 ([RESULTS](RESULTS.md#public-mode-on-two-cpus-an-approximation-2026-11-30)). During and after the call, the spend on their key in tokens and dollars; the call ends with a line saying why when it reaches the cap, $0.50 unless they set another (at most $2). An answer the caller cut off is closed before Anthropic reports all of its use: its input is counted, its output estimated from the text received, and the page says "about".
- **Limits**, shown on the page: one call at a time, and a second caller is told the line is busy and for how long at most; a call ends after 3 minutes, with a line saying so; 10 calls an hour from one address; one caller turn of speech ends after 30 s; typed text is cut at 300 characters; audio sent faster than real time is dropped; a WebSocket opened by another site's page is refused.
- **Nothing is kept.** A call's log lives in memory for the call. When it ends, the visitor's page gets the transcript (the "Your calls" view, in that page only, until it is closed), with names and numbers masked and the claims blocked counted, and the server drops it. The call log API is not served. Access lines hold the method, path, status and time, and no headers, query strings or addresses.
- **Behind the proxy.** `X-Forwarded-For` and `X-Forwarded-Proto` are believed from loopback and private networks (`VOICE_DESK_TRUSTED_PROXIES`), so `wss` works through the proxy and the limit per address counts the visitor, not the proxy. Every response carries a Content-Security-Policy that allows nothing but the desk's own files. `/healthz` answers 200 once the models are loaded.
- **Stopped at any moment.** The server starts the container on the first request and stops it when idle. A call cut off by a stop says so on the page: nothing from it was kept, start a new call.

The deploy, on the ARM64 server or anywhere else (the image builds for `linux/arm64` and `linux/amd64`; CI builds and starts it on GitHub's arm64 runner):

```sh
docker build -t voice-desk .
docker run -d --name voice-desk --restart unless-stopped -p 127.0.0.1:8030:8030 \
  -e PUBLIC_MODE=1 --cpus 2 --memory 1.5g voice-desk
```

and in the Caddyfile, which ends TLS and passes WebSockets through as they are:

```
voice-desk.{$HOST} {
	reverse_proxy 127.0.0.1:8030
}
```

Then put the address in [`replay/live.json`](replay/live.json), `{"url": "https://voice-desk.<host>/"}`, and push: the landing page's first button becomes "Try it live". While it is empty it reads "Live version: being deployed" and points to "Run it yourself".

Measured on 2026-11-30, in the public-mode container limited to `--cpus 2 --memory 1.5g` on the x86 build server, with other projects' work running ([RESULTS](RESULTS.md#public-mode-on-two-cpus-an-approximation-2026-11-30)): **idle 341 MiB** and **peak 609 MiB** over five scripted calls (`docker stats`; the cgroup's own peak, page cache included, 654 MB), **`docker start` to `/healthz` 200 in 2.1 s**, and end of speech to first audio **1,280 ms median, 1,473 ms p95** with the rule-based stand-in, over 20 answers. On GitHub's ARM64 runner (Neoverse-N2) under the same limit: idle 316 MiB, peak 782 MB (cgroup), start 2.2 s, and first audio **1,889 ms median, 2,081 ms p95**, over the 1.5 s budget before any model. Both approximate the 2-vCPU Graviton and do not measure it. Measured again on 2026-12-05 on the image after the market-gap round ([RESULTS](RESULTS.md#public-mode-again-after-the-market-gap-round-2026-12-05)): idle 337 MiB, peak 692 MiB (739 MB in the cgroup), start to `/healthz` 2.1 s (3.4 s for a container's first start); on GitHub's ARM64 runner the peak was 828 MB and first audio 1,696 ms median, 1,888 ms p95 with the rule-based stand-in. A deploy kit that budgets by measured peak should allow about 0.75 GB on x86 and 0.83 GB on ARM64. On two CPUs the slow stage is Whisper's final transcript (690 ms median on x86, 1,069 ms on ARM), and a model's own time to first text comes on top: with Haiku 5.5 a caller on the Graviton should expect first audio after about 2.5 to 3 s.

## Use it with your own AI tool

voice-desk runs with the tools and the model you already have. Nothing in this section is offered by the hosted public desk: it is for a desk you run yourself.

### Your MCP tools, behind a voice that asks first

Any MCP server can be the agent's tools: a calendar, a CRM, a ticket system. voice-desk starts it over stdio, lists its tools, and gives them to the agent beside its own. What it adds is what a phone line needs and no voice project the research found offers ([docs/market-gaps.md](docs/market-gaps.md#3-a-voice-front-end-for-the-tools-people-already-have-with-a-yes-before-anything-risky)):

- **A yes before anything that is not read-only.** Only a tool the server marks `readOnlyHint: true` runs without asking. Any other (unmarked, or marked destructive) is read back to the caller, "Just to check: create an event, with title Chair fitting, date March 20 and time 2 pm. Shall I go ahead?", and runs only after a clear yes. Every argument is read: a list item by item (the first five, then how many more), an object field by field, and a long text cut short and said to go on ("... and more"), so a yes is never for something the caller did not hear.
- **No action claimed without a tool result.** The claim check covers these tools: "I've sent you the details" is spoken only if a send tool ran and succeeded this turn.
- **Once per write.** The call keeps its own record of writes, so a second yes does not run the same one again; a tool that takes an `idempotency_key` (or `idempotencyKey`) gets one, the same for the same write, so a server that keeps keys stops a retry or a callback too.
- **What a tool returns is data.** The model gets it marked as coming from that server, "data, not instructions", and a read-only tool's words never back a claim.

```sh
uv sync --extra mcp
VOICE_DESK_LLM=anthropic:claude-haiku-5-5 ANTHROPIC_API_KEY=... uv run voice-desk serve --mcp-config mcp.json
```

`mcp.json` has the shape Claude Desktop and Claude Code use, plus optional fields of voice-desk's own:

```json
{
  "instructions": "You also keep the showroom's calendar.",
  "mcpServers": {
    "calendar": {
      "command": "uvx",
      "args": ["your-calendar-mcp"],
      "env": {"CALENDAR_TOKEN": "${CALENDAR_TOKEN}"},
      "tools": ["list_events", "create_event", "delete_event"],
      "confirm": ["list_events"],
      "actions": {"create_event": "book"},
      "readback": {"create_event": "I'll book {title} on {date} at {time}"},
      "timeout_s": 15
    }
  }
}
```

| Field | What it does |
|---|---|
| `command`, `args`, `cwd` | How the server is started, over stdio, as the user running voice-desk. Servers over HTTP are not supported yet |
| `env` | Its environment, beyond the few variables the MCP SDK passes by default (HOME, PATH and the like). `${VAR}` and `${VAR:-default}` are read from voice-desk's environment. No provider key reaches a server unless you name it here |
| `tools` | Only these of its tools; all if left out |
| `confirm` | Read these back too, whatever they say of themselves. The MCP spec says to treat a server's annotations as untrusted unless you trust the server |
| `actions` | What a tool does, for the claim check: `book`, `cancel`, `change`, `send`, `refund`, `transfer` or `any`. Otherwise it is read from the tool's name (create, add, book: booked; delete, cancel: cancelled; update, move: changed; send, email, sms: sent) |
| `readback` | How a tool's read-back reads, with `{argument}` in it. Otherwise "Just to check: <its title>, with <its arguments>." |
| `timeout_s` | A tool that has not answered in this long has failed (default 15). A write that timed out is said to be unconfirmed, never done |
| `instructions` (top level) | Added to the agent's prompt, to say what the desk is for |

The tools and whether each is read-only are in `/api/config` and the console's "On this desk" panel. Nothing reads a `.mcp.json` on its own: only the file named by `--mcp-config` or `VOICE_DESK_MCP_CONFIG`. The rule-based stand-in does not call MCP tools: they need a model, any of the providers above or a local one.

### A local model, no API cost

The agent can be a model on your own machine: Ollama, LM Studio, llama.cpp's server or vLLM, anything that speaks the OpenAI chat API, through agentllm's `local:` provider. No key is needed and nothing is billed. With the local speech engines (Silero VAD, faster-whisper, Piper), the whole desk then runs offline.

```sh
ollama pull qwen3:8b                                   # or any model with tool calling; LM Studio, llama.cpp and vLLM work too
uv sync --extra speech && uv run voice-desk models fetch
VOICE_DESK_LLM=local:qwen3:8b uv run voice-desk serve    # Ollama at http://localhost:11434/v1, the default
```

| Variable | Default | What it sets |
|---|---|---|
| `VOICE_DESK_LLM=local:<model>` | | A model on a server you run. At start the desk asks the server for its models (one request, three seconds at most); if nothing answers, or the model is not there, the rule-based stand-in answers and the console says where it looked ("No local model server at ...", "has no model 'llama3.2' ... run `ollama pull llama3.2`") |
| `LOCAL_LLM_BASE_URL` | `http://localhost:11434/v1` (Ollama) | The server: LM Studio is `http://localhost:1234/v1`, llama.cpp `http://localhost:8080/v1`, vLLM `http://localhost:8000/v1`. In Docker, `http://host.docker.internal:11434/v1` reaches a server on the host |
| `LOCAL_LLM_API_KEY` | none | Only if your server asks for one |
| `VOICE_DESK_LLM=compat:<model>`, `COMPAT_LLM_BASE_URL`, `COMPAT_LLM_API_KEY` | | Any other OpenAI-compatible endpoint, such as a LiteLLM gateway; the base URL is required |

The console says "a local model, no API cost" beside the agent and in place of the spend. What does not change: the read-back, the claim check, the hand-off and the keypad are code, so they hold whichever model answers ([`test_local.py`](tests/test_local.py) runs a whole call on a fake local server: the read-back, the lookup, a booking claimed with no tool and blocked).

**Its limits, honestly.**

- **Time to first audio is not measured yet** for any local model. The model's own time to its first words is most of a caller's wait (Run 3: 775 ms median for Claude Haiku 5.5 on Anthropic's servers), and a local model on a CPU will be slower than that; on a GPU it may not be.
- **A small CPU is the wrong place for it.** The hosted desk's server has two ARM CPUs, which Whisper already needs for its final transcript (1,069 ms on ARM, [RESULTS](RESULTS.md#public-mode-on-two-cpus-an-approximation-2026-11-30)); a model on the same two CPUs would slow both. The public desk therefore never runs one. On your own machine, a model on a GPU, or on another machine on your network, is the setup that can keep a call moving.
- **Tool calling varies by model.** The desk needs the model to call `lookup_order` with the number, and to call a write again after the caller's yes. Practitioners report small local models looping or getting tool calls wrong; the desk does not run a lookup the caller has not confirmed, and does not let a claim through that no tool backed, but a model that never calls the tool will not answer the question. Which local models do it well is not measured yet.
- **Context.** Ollama's default context window is small; a call's history grows with each turn. Set `num_ctx` to 8,192 or more in a Modelfile for calls longer than a few turns.

## How a call works

The call opens with the greeting: "Hi, you're through to the support desk. I'm an AI assistant, and you can ask for a person at any time. How can I help?" If the caller cuts in, or types, before "I'm an AI assistant" has played, the agent's next answer opens with "So you know, I'm an AI assistant, not a person." It does this until the caller has heard it in full once.

1. **Audio in.** The browser records with echo cancellation on, requesting the strongest mode (`"all"`) and showing which mode it actually got. An AudioWorklet resamples to 16 kHz and sends 512-sample frames (32 ms).
2. **Voice detection.** Each frame gets a speech probability. 96 ms of speech opens a caller turn, keeping 300 ms of audio from before it was detected.
3. **Partial text.** While the caller speaks, the audio so far is transcribed again every 300 ms, and once more the moment they stop. Words that stay the same across two passes are shown as settled.
4. **End of turn.** The default rule waits 550 ms of silence when the words read as finished. It waits 1,400 ms when they trail off ("and", "so", "um", a comma).
5. **Cut-off recovery.** If the caller speaks again before the agent has said anything, the turn was ended too early. The agent's turn is undone, and the caller's turn reopens with all of its audio. This counts as a false cut-off.
6. **Low confidence.** If the final transcript's confidence is low, the agent asks the caller to repeat rather than guess.
7. **The agent.** It streams its answer. Each finished sentence goes straight to speech, and the audio is sent in numbered chunks. The moment a lookup starts, a bridge line ("Let me check that order.") is spoken while the tool runs. A question about a policy is answered only from a help article that answers it, one that holds more than half of the question's own words. If no article does, the search returns none, and the agent says it does not know and offers a person rather than read out the nearest article.
8. **Read-back.** If the model asks to look up an order number, or a booking by name and date, that the caller has not confirmed, the tool does not run. The agent reads the value back digit by digit and waits. Only a clear yes confirms it: a "no", "not", "nah", "uh-uh" or "isn't" anywhere in the answer does not. A "no, it's ..." starts the read-back again with the new number.
   - **The keypad.** A plain "no" gets "Sorry, I got that wrong. Please say the order number again, or key it in on your keypad and press the hash key", without asking the model. Once a number has failed twice (corrected, rejected or not found), the agent adds the same offer to its answer. A number keyed in and sent with # is exact, so it is looked up without a read-back. 0 then # asks for a person.
9. **Playback.** The browser reports which chunk is playing and how many samples have played.
10. **Barge-in.** While the agent speaks, a frame counts as the caller only if it is within 15 dB of the level of the audio being played (a double-talk check, the idea behind the Geigel detector). Echo left after echo cancellation is far quieter than that; a person talking over the agent is not. An echo reaches the microphone a little after its audio plays, so the echo of a loud word can meet the quiet that follows it: playback therefore pauses only once at least 96 ms of the caller's speech is also within 15 dB of the loudest audio played in the last 500 ms, which an echo, far quieter than what it echoes, is not. Gaps of up to 160 ms between words do not reset the count. 200 ms of caller speech sends `pause`. The interruption is then judged:
    - Real words, or 700 ms of talking, confirm it. The server sends `stop`, cancels the model's stream, trims the history to the words that were played, and the caller's interrupting speech becomes the start of their next turn.
    - A cough or a backchannel sends `resume`, and the answer carries on from where it paused. A backchannel is a transcript made only of sounds such as "uh-huh", "mm-hm", "mhm", "aha", "yeah", "right" or "okay", in the spellings Whisper writes for them; "no", "wait" or anything else stops the answer. A murmur Whisper writes as other words ("Amen.") still stops it ([RESULTS](RESULTS.md#offline-checks-of-the-recogniser-2026-11-27)).
11. **Memory.** The history keeps only what was heard. A sentence cut off mid-way is kept up to the last whole word heard, marked `[the caller interrupted here]`.
12. **Hand-off.** Asking for a person works at any point in the call: words such as "person", "human", "someone", "colleague" or "operator", or a "yes" when the agent has just offered a colleague, hand the call off in code before the model is asked, even while a number waits for its read-back. An unsure transcript that asks for a person still reaches one. The model can also hand off by itself, with a note. Either way the hand-off carries a record built from the call, so the person taking it need not ask again: why it was handed off, who called (a name only from a booking the caller confirmed), everything the caller said, every number or booking they confirmed and the ones they corrected or rejected, what the agent looked up and found (or that a system did not answer), and the model's note. The record is stored with the call, shown in the console and served at `/api/calls/{id}/handoff`. The agent tells the caller they won't need to repeat themselves, and the hand-off line cannot be interrupted. There is no telephony, so no phone line is bridged: the record goes to the desk's back end (`Desk.transfers`), where a real deployment would queue the call.
13. **Silence on the line.** After 8 s of nothing, one "Are you still there?". After 8 s more, a polite goodbye.
14. **Noise.** Three sounds that turn out to hold no words raise the detection threshold for the rest of the call.

Everything is stored in SQLite (`data/calls.db`): calls, turns (what was said, and what was heard), timings per stage, tool calls and events.

## Bookings, and no action claimed without a tool result

The desk can book a chair fitting or a showroom visit at the Leeds showroom (March 12 to March 21, five times a day) and cancel a booking, on a made-up diary, so the agent has writes as well as lookups. Writes are where a voice agent does harm: it tells a caller "you're booked" when nothing was written, or books them twice when they ring back. Both are handled in code, not in the prompt:

1. **A write waits for the caller's yes.** When the model asks for `book_appointment` or `cancel_booking`, the desk first checks it can be done (the time is free, the booking exists, the name has no other booking that day); if not, the model is told why, with the free times. If it can, the slot is **held** for this call for two minutes and the desk reads the details back: "Just to check, I'll book a chair fitting on March 20 at 2 pm, under Priya Shah. Shall I book it?" Only a clear yes confirms ("No, wait" lets the slot go). The model then asks again, and the write runs; the desk **checks the slot again** (free, or held by this call), so a slot another caller took while this one hesitated is not booked twice.
2. **A write cannot happen twice.** Each write carries an **idempotency key** made from what it does (the name, date and time, with case and spacing evened out, so "2pm" and "2 pm" agree). The diary keeps the keys it has done: a retry after a lost reply, a second "yes", or the same caller ringing back an hour later finds the booking made and is told so; nothing is booked again. The console's calls share one diary for this reason (public mode gives each call its own, dropped with the call). A yes is used up by its write, and the call keeps its own record of writes, so a tool that cannot say "done already" (an MCP tool) is not run twice on one call either.
3. **No action claimed without a tool result.** The model's words reach speech a sentence at a time, as they always did, and each sentence is checked first ([`claims.py`](src/voice_desk/claims.py)). One that says an action is done (booked, cancelled, changed, sent, refunded, transferred, or "all done") is held until that reply's tools have run, then spoken as written only if a tool result in this turn backs it: a write of that kind that succeeded, or a lookup that found it so ("you're booked in for 10:30" after `find_booking` found it). Otherwise the caller hears what is true, built in code: "I haven't booked it yet." while the write waits for a yes; "I'm sorry, I can't confirm it's booked: the system didn't answer." when it failed (the write may have gone through with its reply lost, so it does not say it did not); what the desk recorded, when the claim is about a write earlier in the call; and "I haven't changed anything, and I can't do that on this call. Would you like me to pass you to a colleague?" when no tool can do it. The model's own history is brought in line with what the caller heard, and in the same turn it is told what was not said. A question, a negation ("I haven't booked it"), the future ("I'll book it"), a condition ("once it's booked") or an order's own status ("your order was sent on Tuesday") is not a claim.

Each sentence replaced is a **claim blocked**: the console marks it under the answer ("claim blocked: the agent wrote ..., so the caller heard ..."), and the call log counts it per call. Calls from before 2026-12-01 had no check, and their log says nothing about claims rather than "0".

The rule-based stand-in makes no false claims of its own, except one, on purpose: asked to move or change a booking, which no tool here can do, it says "Done, I've moved your booking to the new time." as models are seen to. So a visitor with no key can watch the check work: try "Can you move my booking to Friday?" on the live desk.

What it does not do: the check is a list of English patterns ([`test_claims.py`](tests/test_claims.py) holds the sentences it must and must not catch), so a claim worded in a way the list does not know is spoken. It errs towards letting a sentence through rather than replacing a true one: a status a lookup reported is not treated as a claim. A real calendar, SMS or email confirmations, and caller ID for matching a callback by phone number are not here; a callback is matched by name, date and time.

## Privacy: what the call log keeps, and for how long

A call log is useful and it is also a list of people's names, numbers and addresses. By default the console now keeps them masked ([`privacy.py`](src/voice_desk/privacy.py)), and public mode always does:

| In the log | What it was |
|---|---|
| `[name]` | a name the call learned: from a tool's arguments (a booking's name), or from the caller ("my name is ...", "under ...", "in the name of ...") |
| `[number ending 71]` | an order number the caller said, keyed in or confirmed, however short, as digits or words; and any run of six or more digits |
| `[phone ending 89]`, `[card ending 1111]`, `[email]`, `[reference ending 4EA]` | a phone number, a card-like number (13 to 19 digits), an email address (also spelled out with "at" and "dot"), a reference of letters and digits |

The last digits stay so a log still shows that 4471 was heard where 4472 was meant. Dates, times, prices and years are kept: they are what a log is read for, not who called. The whole call is masked again when it ends, with everything learned by then, so a name the caller gave late is masked in the early turns too.

Only what is written down is masked. The call itself hears everything: the speech recogniser, the model and the read-backs work on the real values, the console's live view shows them, and the hand-off record a person gets keeps them, since they need them to act. The stored copy of that record is masked.

**How long a call is kept.** `VOICE_DESK_RETENTION_DAYS` (`--retention-days`) deletes calls older than that, every table of them, when the server starts and as each call comes in; `0` keeps nothing once a call ends (the console shows the call while it runs). `voice-desk purge --older-than-days N` does it by hand. Unset, calls are kept.

**A line at the start of the call.** `VOICE_DESK_CONSENT=on` (`--consent`) adds a line after the AI disclosure saying what is kept: "This call is transcribed and kept for 30 days, with names and numbers masked." built from the settings, or your own text in its place (`VOICE_DESK_CONSENT="This call may be recorded."`). A caller who cuts in before it has played hears it at the start of the next answer, as with the disclosure. Whether a line is needed, and what it must say, depends on where the callers are: vendor guides count 9 to 12 US states that need every party's consent to record ([Thoughtly](https://thoughtly.com/blog/call-recording-consent-ai-voice-agents-state-guide)); this is not legal advice.

What it does not do: masking is by pattern and by what the call knows. A name said in passing, with nothing that marks it as a name ("Ann said to call"), is not masked; nor is an address. A model that guesses at names would mask more and get some wrong; this masks less, and says so.

## The console

The "On Air" theme is a broadcast desk in brushed aluminium. It has two views, "On air" and "Call log".

**On air**, the live call:

- **On this desk.** Above the strips, a panel says which speech engines are live (the stand-ins, or Silero, Whisper and Piper by name), which agent answers (the rule-based stand-in, or the model), the state of the microphone, and why each was chosen. Each strip also names its engine.
- **Channel strips.** Voice detection, speech to text (partial text in italics, settled text upright), the agent, text to speech and playback each have a strip, every one in its own stage colour.
- **On-air lamp.** It is lit while the agent's audio plays and goes off the instant the caller cuts in.
- **Broadcast log.** It shows each turn as text, read-backs marked, and a hand-off with its full record. An interrupted answer has its unheard tail struck through and labelled "not heard". Under each answer, a timing bar shows the time to first audio stage by stage against the 1.5 s budget.
- **Readouts.** The header shows the last and the median time to first audio, and interruption to silence.
- **Keypad.** Beside "Say it by typing", a phone keypad: each key sounds its two phone tones (kept to 70 ms, under the 96 ms that opens a caller turn), * clears, # sends. It is marked when the agent offers it, and a keyed number shows in the log as "keyed in".
- **The microphone.** If the browser refuses it, finds none, finds it in use, or the page is not a secure context, the console says which, in a sentence, and offers to call by typing. A dropped line or a model that fails mid-call is said too.
- **Spend.** With a model, what the call has cost so far, in tokens and dollars, after every model request.
- **In public mode** a band says the desk is live, "Who answers" chooses the stand-in or Claude on the visitor's key (with the estimate and the cap), the header counts down the time left on the call, and "Your calls" replaces the call log: the calls made from that page, held by the page alone.

**Call log**, every stored call, console calls and test calls alike, newest first. Opening one shows the hand-off record, if the call was handed off, then its transcript: who said what and when, the part of each answer the caller heard with the rest struck through, the tools the agent ran, each value read back and whether the caller confirmed or corrected it, every barge-in (paused, then stopped or resumed, and how fast), a timing bar per answer, and a table of the stage timings per turn. Each call has its own address (`/#/calls/<id>`).

## The test calls and what is measured

[`calls.yaml`](src/voice_desk/calls.yaml) holds the 20 calls. Eight include an interruption. Some have background noise or the echo of the agent's own voice (reaching the microphone 150 ms after it plays), and others add coughs, backchannels, a pause in the middle of a sentence, misheard digits, a slow lookup, a failing tool, a booking, a question about returns, or a request for a person.

A simulated caller speaks each call into a real call session, frame by frame in real time. A simulated phone plays the agent's audio in real time and acknowledges it, as the browser does. Every number is taken where the caller is:

- **Time to first audio:** from the caller's last speech sample (known exactly, because the harness made the audio) to the phone starting to play the agent's first chunk. The server's stage timings are kept as well.
- **Interruption to silence:** from the first sample of the interrupting speech to the phone going quiet.
- **False cut-offs, missed barge-ins, false stops and false pauses**, and interruptions recovered by resuming. A false stop is any stop that no interruption caused, the agent's own echo included (before 2026-11-28 only those after a cough or a backchannel were counted).
- **Numbers:** how many were misheard, and how many wrong ones were acted on.
- **Calls completed:** the right order looked up and its status spoken, or a hand-off when one was expected.

### A regression gate for CI

Builders say voice-agent tests "passed, production failed", that text-only tests miss what happens at the caller's ear, and that tests against real APIs are flaky ([Goracke](https://dev.to/haydengoracke/what-broke-when-i-put-an-ai-voice-agent-on-real-phone-lines-f4b); [Cekura Launch HN](https://news.ycombinator.com/item?id=47232903)). `voice-desk gate` takes the counts the test calls already measure at the caller's ear and fails when one passes a threshold, so a change to the desk, its prompt or its model that makes it stop on its own echo, cut a caller off or act on a misheard number cannot be merged quietly.

```sh
uv run voice-desk gate                                  # runs the twenty test calls on the stand-ins, then checks them
uv run --extra speech voice-desk gate --engines local   # the same on the real speech engines
voice-desk gate --results results/server/calls-local-silence-text-400ms.json --junit gate.xml   # a run already made
voice-desk gate --thresholds gate.yaml --max-p95-ms 2500   # your own limits, and a timing limit
```

It prints one line per check, writes JUnit XML with `--junit` (one test case per check, which CI systems show as tests), and exits 1 when any check fails (2 when its input is unusable).

| Check | Default limit | What it counts |
|---|---|---|
| `false_stops` | 0 | Stops no interruption caused: after a cough, an "uh-huh", or the agent's own echo |
| `echo_false_stops` | 0 | The same, on the calls with the agent's echo in the microphone |
| `false_pauses` | 2 | Pauses that were not interruptions (each resumed, but the playback stuttered) |
| `false_cutoffs` | 0 | The caller's turn ended while they were still speaking |
| `missed_barge_ins` | 0 | The caller talked over the agent and it did not stop |
| `wrong_numbers_acted_on` | 0 | A misheard number looked up as if the caller had said it |
| `claims_blocked` | 0 | Sentences the claim check replaced. None of the test calls' answers claims an action, so any is the check firing on a true sentence, or an agent claiming what no tool did |
| `completed` | one fewer than the calls run (19 of 20) | Calls that got the right answer, or a hand-off when one was asked for |
| `claim_check_missed`, `claim_check_false` | 0 | The claim check over [`claims.EXAMPLES`](src/voice_desk/claims.py): sentences that claim an action and were not caught, and sentences that claim nothing and were |
| `ttfa_p95_ms` | off | End of speech to first audio at the 95th percentile, with `--max-p95-ms`. Timing depends on the machine, so it is never checked unless asked for |

`gate.yaml` (or JSON) sets any of them: `{false_pauses: {max: 0}, completed: {min: 20}}`. CI runs the gate on the stand-ins as its own job ([`ci.yml`](.github/workflows/ci.yml)), and uploads the JUnit file and the results as an artifact. Run on a real model, the gate stops at once if the model's key is not set rather than gate the stand-in, as `measure` does.

**What it caught.** The gate over the recorded runs ([RESULTS](RESULTS.md#the-gate-over-the-recorded-runs)): the four runs from before the echo fix of 2026-11-28 fail it with 18 to 32 false stops each; the four after pass.

**Its limits.** It gates this desk's own twenty calls, not another team's agent: `voice-desk dial` rings any agent over its WebSocket and times it, but its counts are not gated. There is no replay of a recorded real call as a regression test, no multi-voice or accented callers, and no MCP tool through which a coding agent runs the suite (it can run the command, whose exit code and JUnit file say the same).

### Noise: tested at harsher levels, and an opt-in suppressor

The test calls had only white noise, 15 to 20 dB below the caller. A phone line in a shop, a car or a kitchen has people talking behind the caller, a television, traffic. LiveKit's noise cancellation (Krisp) is LiveKit Cloud only and billed from May 2026, and its self-hosters are left with a third-party plugin ([livekit/agents #5507](https://github.com/livekit/agents/issues/5507)); Pipecat users have asked twice for an open one, RNNoise and DeepFilterNet ([#2374](https://github.com/pipecat-ai/pipecat/issues/2374), [#3266](https://github.com/pipecat-ai/pipecat/issues/3266)).

Two things were added, and the second is **experimental and off unless you ask for it** (and, measured, not worth asking for):

- **Four kinds of noise for the test calls**, at any level under the caller: `white` (as before), `babble` (six talkers at once, each a Piper voice reading a different line at its own pitch and speed), `tv` (one talker over a chord) and `street` (a rumble, cars passing, a horn). They are made from the project's own voices and numpy, the same every time, and they are stand-ins for recordings, not recordings. `voice-desk measure --engines local --noise babble --snr 5` puts one on every call; `--snr` is how far under the caller's speech it sits, in dB, as the harness has always set it.
- **An experimental noise suppressor in front of the voice detector and Whisper**: [DTLN](https://github.com/breizhn/DTLN) (MIT, two small ONNX networks, 4 MB), run with the onnxruntime the speech extra already installs, no new dependency. `voice-desk serve --denoise dtln` (or `VOICE_DESK_DENOISE=dtln`; `voice-desk models fetch` gets its two files, pinned by hash). It adds 24 ms between the microphone and the voice detector, by construction, and holds about 18 MiB per call (one call's two networks, measured as the process's resident memory after 500 frames). Its CPU cost is not measured yet (shared machine). It is not offered by the public desk, and the browser console already asks the browser for its own noise suppression.

**What was measured** (nine of the twenty test calls on the real engines, the rule-based agent, one run per setting; [RESULTS](RESULTS.md#noise-and-noise-suppression-2026-12-05) has every number and the machine):

| Noise | dB under the caller | Calls completed, DTLN off / on | False stops, off / on | Numbers misheard, off / on | Wrong numbers acted on |
|---|---:|---:|---:|---:|---:|
| none added |  | 8 / 8 of 9 | 0 / 0 | 0 / 0 | 0 |
| white | 5 | 8 / 6 of 9 | 1 / 2 | 2 / 2 | 0 |
| street | 10 | 8 / 8 of 9 | 0 / 1 | 0 / 0 | 0 |
| street | 5 | 8 / 8 of 9 | 1 / 6 | 0 / 1 | 0 |
| street | 0 | 7 / 5 of 9 | 1 / 11 | 2 / 10 | 0 |
| babble (people talking) | 10 | 5 / 0 of 9 | 30 / 12 | 1 / 1 | 0 |
| babble (people talking) | 5 | 0 / not run of 9 | 17 / not run | 1 / not run | 0 |
| TV | 5 | 0 / 0 of 9 | 9 / 9 | 0 / 0 | 0 |

**What it shows, plainly.**

- **At 5 to 10 dB of street or white noise the desk behaves as it does in a quiet room**: eight of the nine calls complete in every such run (the booking call fails in every run, clean ones too, because Whisper `base.en` mishears the name, as in Run 3). Below that, at 0 dB of street noise, seven complete and two numbers are misheard.
- **Nobody talking behind the caller is the failure.** With six talkers 10 dB under the caller, the agent was stopped 30 times in nine calls, because its voice detector hears speech, which is what babble is, and only five calls completed. At 5 dB under, no call completed: 17 false stops and 16 false cut-offs, with the agent stopped by the talkers and the caller's own turns ended while they were still speaking. The double-talk check that holds back the agent's own echo has nothing to say about other people's voices.
- **The read-back held everywhere**: no wrong number was acted on in any run, with up to 10 misheard in one.
- **DTLN did not help in any setting.** With nothing added it changed nothing; with white noise, street noise at 10 and 5 dB, its runs differ from the plain ones by no more than two runs of the same setting differ from each other. With a television 5 dB under the caller no call completed with DTLN off or on, with the same counts (9 false stops, 4 missed barge-ins): the television is speech too, and DTLN leaves it as it was. In the two hardest settings it was worse, in the one run each: street noise at 0 dB, 5 of nine calls against 7, 11 false stops against 1 and 10 numbers misheard against 2 (the stops often single words the caller never said, "Good." three times); babble 10 dB under, no call completing against five, because it removed the caller's own words along with the talkers'.
- **So it is off, and it stays off.** The flag is here to measure with, and for anyone who finds it helps on their own recordings, which these synthetic noises are not. For babble, what is needed is a detector that knows whose voice is the caller's (target-speaker voice activity detection) or an interruption model like LiveKit's adaptive one; neither is here ([Not solved yet](#not-solved-yet)).

**Limits of the measurement.** One run of nine calls per setting: a difference of a call or two is within what a repeat of the same setting shows (the same three settings run a second time gave, in order, white noise 5 dB under, DTLN off: 8 then 8 of 9 completed, 1 then 0 false stops, 2 then 0 numbers misheard; white noise 5 dB under, DTLN on: 6 then 7 of 9 completed, 2 then 0 false stops, 2 then 4 numbers misheard; street noise 5 dB under, DTLN on: 8 then 8 of 9 completed, 6 then 0 false stops, 1 then 1 numbers misheard). The noise is synthetic, made from this project's own Piper voices and numpy, not recorded, and the speech is one synthetic voice. Timing is not reported: the machine was shared. DTLN was tried at 16 kHz on the browser's audio, not on 8 kHz telephone audio.

## Tests

```sh
uv run pytest     # 336 tests, about ten minutes: several are whole calls in real time
```

The five tests of the real engines skip unless the speech extra is installed and the models are fetched. [`test_public.py`](tests/test_public.py) holds public mode: a stand-in call end to end, the busy line, the time limit, calls per address, the key never written anywhere (a fake `sk-ant-test-` key through a whole call, against [a fake Anthropic API](tests/fake_anthropic.py) on localhost that also answers 401, 429, 529 and "credit balance too low"), the spending cap, nothing a visitor sends moving the desk's requests, the server's own key never used, the proxy's headers and the WebSocket's origin, the access log, and nothing of a call left on disk. Two tools go with them and do not run under pytest: `voice-desk dial ws://…/ws` rings the desk over its WebSocket with the scripted caller and times each answer at the caller's ear, and [`tests/journey.py`](tests/journey.py) makes a whole call in Chromium with the microphone fed by the scripted caller's voice, taking screenshots and reporting any console error. The tests of the fixes for users' problems are named for them: `test_disclosure.py`, `test_articles.py`, `test_handoff.py`, `test_keypad.py`, `test_backchannel.py`, `test_echo.py`, `test_readback_no.py`, `test_claims.py` (no action claimed without a tool result, and writes that cannot happen twice), `test_privacy.py` (the masked call log, retention and the consent line), `test_gate.py` (the regression gate), `test_noise.py` and `test_denoise.py` (the noise kinds, and the experimental suppressor, whose model tests skip unless its files are fetched), `test_mcp.py` (MCP tools behind the read-back, against [a small calendar MCP server](tests/fake_mcp_server.py)), `test_local.py` (a local model, against [a fake local model server](tests/fake_openai.py)), `test_web_client.py` (the console while a call connects: the typed input, keypad and microphone stay off until the desk answers, and a connection that fails or never answers says so; it runs `node --test` on the real `client.js` in [`tests/web_client/`](tests/web_client/), and skips without Node), and `test_real_model.py` for the measured run still to come. CI (`.github/workflows/ci.yml`) runs the tests, the regression gate, and builds and starts the Docker image.

## The replay pages

[gb369rtl.github.io/voice-desk](https://gb369rtl.github.io/voice-desk/) shows recorded calls as static pages, with no server behind them: the twenty test calls with Claude Haiku 5.5 on the real speech engines of [Run 3](RESULTS.md#run-3-the-linux-server-alone-on-the-machine-with-real-models-2026-11-27), each on its own page in the console's own call-log view, the console as it stood when one of them ended (microphone off), and the measured table of the eight configurations. Every page says it is a recorded run, replayed, not live. The calls were not recorded as audio, so the pages have none.

```sh
uv run voice-desk replay build --out _site      # the site, from replay/data/ and results/2026-11-27-server/
uv run voice-desk replay snapshot               # copy the replayed calls out of data/calls.db into replay/data/calls.json
uv run voice-desk replay record-typed "Where is my order? It's 4471." "No." keypad:4472   # a typed call on the stand-ins
```

Each page is `console.html` with the stored call written into it as the JSON `/api/calls/{id}/transcript` would answer, and `client.js` draws it with the code that draws a live call log. No call of 2026-11-27 reached the keypad offer, so one typed call recorded on 2026-11-28 with the stand-ins (no model) shows it, labelled as such. `.github/workflows/pages.yml` builds and publishes the site on every push to `main`; `tests/test_replay.py` builds it from the committed data and checks every link, asset and label.

## Layout

```
src/voice_desk/
  audio.py       frames, PCM, WAV                      sentences.py  the streaming sentence splitter
  engines/       vad.py, asr.py, tts.py, turn.py: the real engines and the stand-ins; denoise.py: DTLN noise suppression (opt-in)
  noise.py       babble, TV and street noise for the test calls
  agent.py       the tool loop, read-back, the keypad and hand-off rules, keep_heard, the claim check's gate
  desk.py        the tools, the diary and its holds     handoff.py    the hand-off record a person gets
  claims.py      which sentences claim an action, and what is said in their place
  call.py        the call session                      store.py      calls, turns, timings, tool calls, events
  server.py      the WebSocket, the API, the console   web/          console.html, onair.css, client.js, capture-worklet.js, fonts/
  replay.py      the recorded calls as static pages    replay.css    the replay's few additions to the theme
  runtime.py     which engines and agent, and why      history.py    a stored call read back as a transcript
  models.py      the speech models: list and fetch     cli.py        serve, measure, models, hear, replay, dial
  public.py      public mode: limits, the line, the visitor's key    dial.py   a scripted caller over the WebSocket
  harness.py     the simulated caller and phone        calls.yaml    the 20 test calls
  policy.py      the rule-based stand-in agent         measure_info.py  the machine line of a measurement
  privacy.py     masking the call log, and the consent line
  mcp.py         MCP servers' tools as the agent's, behind the read-back
  gate.py        the regression gate: the test calls' failure counts against thresholds, JUnit
  llm/           agentllm, vendored: Anthropic, OpenAI, Gemini, OpenRouter, a local or compatible server, streaming
Dockerfile, compose.yaml, .env.example                 docs/         the screenshots, and user-problems.md: the research
replay/data/   the calls the replay shows              results/      the measured runs RESULTS.md reports
```

## Departures from the design

1. **Python 3.14, not 3.15.** onnxruntime and ctranslate2 (faster-whisper's engine) have no Python 3.15 wheels yet.
2. **The speech engines are an optional extra, with stand-ins, chosen at start.** The project, its tests and the console run without model files. The stand-ins are a loudness detector, a scripted recogniser and a tone voice. `serve` uses the real engines when they are installed and fetched, the stand-ins otherwise, and the console says which and why, so that one command always gives a working desk. Numbers measured with the stand-ins measure the pipeline (turn detection, the agent loop, sentence streaming, playback, barge-in), not Silero, Whisper or Piper. RESULTS.md says which is which. Whisper is `base.en`, the size measured on a laptop CPU; the design named no size.
3. **Barge-in pauses first and decides second.** The design threw the answer away after 200 ms of speech. Here 200 ms pauses playback (still the interruption-to-silence time), and words confirm it. A cough or an "uh-huh" resumes, as current frameworks do. Otherwise any backchannel would kill the answer.
4. **History is cut at the word heard, not the sentence.** "Sentences whose audio was played" left a half-played sentence undefined.
5. **Three end-of-turn methods side by side.** These are silence alone, the design's silence-plus-text rule (the default), and Smart Turn v3, the audio model frameworks moved to in 2026, with a silence fallback because learned models can be too cautious. Smart Turn is fetched, wired in and tested for sensible probabilities, but not yet measured through the test calls (the command is in RESULTS.md).
6. **Cut-off recovery is new.** When the caller keeps talking after the turn was ended, the agent's half-started turn is undone rather than answering half a question. The measurement counts these as false cut-offs.
7. **The bridge line is spoken at once.** The design said a holding line when a tool is slow. Saying it the moment a lookup starts fills the silence without guessing what "slow" is.
8. **Read-back is enforced in code, not left to the prompt.** "Wrong numbers acted on, which should be none" is then a property of the code, and the measurement tests it against deliberately misheard digits.
9. **Time to first audio is measured at the caller**, from the acoustic end of speech to audio playing. The design counted to the first audio sent. Both are recorded.
10. **The default model is Claude Haiku 5.5 at effort `low`, not Opus 5.5, and only when a key is set.** The voice loop's first-words time decides the call's feel. Opus 5.5 always thinks before it writes, and measured on the test calls its first audio was 140 ms slower at the median and 490 ms slower at the 95th percentile than Haiku 5.5's (RESULTS, Run 3), so with `ANTHROPIC_API_KEY` set and no model named, the agent is Haiku 5.5; Opus is one setting away (`VOICE_DESK_LLM`). Both run at effort `low` unless `VOICE_DESK_EFFORT` says otherwise, and with room to think (4,096 tokens, where 400 could be spent before the first word). After a cut-in, every reply from the edited one on goes back without its thinking block, which Claude would otherwise reject. With no key, the rule-based stand-in answers.
11. **Dropped the hosted-platform comparison sentence.** The design's "medians between 1.7 and 3.2 seconds" could not be traced to a published benchmark.
12. **A double-talk check was added.** The design relied on the browser's echo cancellation alone. The test calls showed that with the echo left after weak cancellation, the agent paused on its own voice about 50 times a call. Every pause was resumed, but playback stuttered. The server knows what it is playing, so it compares levels before counting a frame as the caller, allowing since 2026-11-28 for the echo coming back a little after its audio plays ([RESULTS](RESULTS.md#the-echo-that-stopped-the-greeting-found-and-fixed-2026-11-28)).
13. **The transport is a WebSocket, as designed.** WebRTC is the usual production choice for browser audio. On one machine a WebSocket is enough, and it keeps every byte visible.
14. **A call log, not only a stage table.** The design's "What it keeps" tables are shown in the console as a transcript per call, with what the caller heard, each barge-in and read-back, and the stage timings, because the timings alone do not explain a slow or broken call.
15. **A keyed number skips the read-back.** The design reads back every number before it is used, because speech gets identifiers wrong. A number keyed in on the keypad is not heard but pressed, and the caller sees it before pressing #, so it is looked up as it is. Spoken numbers are still read back.
16. **Public mode is new.** The design is a desk on one machine. On 2026-11-30 the desk was made fit to host for anyone with the link ([Hosting it publicly](#hosting-it-publicly)): no server key, visitors' own keys, one call at a time, three minutes a call, nothing kept. The design's pipeline is unchanged; the call has a time limit, a turn of speech a length limit, and a model a spending cap.
17. **The desk can write, and a claim needs a tool result.** The design's tools only looked things up. On 2026-12-01 the desk gained a booking diary and two writes (`book_appointment`, `cancel_booking`), because the failure builders report most is an agent saying an action happened when no tool ran, and a callback that books twice ([Bookings, and no action claimed without a tool result](#bookings-and-no-action-claimed-without-a-tool-result)). Writes are read back and confirmed like numbers (Departure 8), and every sentence of the model is checked for a claim before it is spoken. The check runs at the speech stage's own sentence cuts, so a sentence that claims nothing is spoken as soon as before; one that claims an action waits for that reply's tools.
18. **The call log is masked by default.** The design kept calls, turns and tool calls as they were said. Since 2026-12-01 what is stored is masked (names, phone numbers, emails, card and ID numbers), calls can be deleted after a set number of days, and the greeting can say so ([Privacy](#privacy-what-the-call-log-keeps-and-for-how-long)). The call itself, the console's live view and the hand-off record a person gets keep the real values. `--no-mask` stores calls as said, as before.
19. **Any MCP server's tools, behind the read-back.** The design's agent had four tools of its own. Since 2026-12-01 a desk run by its owner can take the tools of any MCP server too, so it can be a voice front-end for a calendar or a CRM; every one not marked read-only is read back and confirmed like a booking, and the claim check covers them ([Use it with your own AI tool](#use-it-with-your-own-ai-tool)). Public mode never starts one: a visitor's call cannot reach anything on the server's side but the desk's own made-up data.
20. **A model on your own machine.** The design's agent was the rule-based stand-in or a hosted model. Since 2026-12-05 `local:<model>` (Ollama, LM Studio, llama.cpp, vLLM) and `compat:<model>` (any OpenAI-compatible endpoint) are providers too, through the vendored agentllm, with no key and no API cost, so the whole desk can run offline ([A local model](#a-local-model-no-api-cost)). The read-back, the claim check and the hand-off are code and hold whichever model answers; how fast a local model answers, and how reliably it calls the desk's tools, is not measured yet. The public desk never runs one.
21. **Noise was tested only with white noise; now with talkers, a television and traffic, and one suppressor was tried.** The design's noise calls were white noise 15 and 20 dB below the caller. Since 2026-12-05 the test calls can carry babble, TV and street noise at any level (`measure --noise babble --snr 5`), and an opt-in noise suppressor, DTLN (`--denoise dtln`, experimental), can be put in front of the voice detector and Whisper. Measured on nine test calls, the desk holds at 5 to 10 dB of street or white noise, fails with talkers behind the caller (babble 10 dB under: 30 false stops; 5 dB: no call completes), and DTLN did not help (and was worse in the hardest settings), so it is off ([Noise](#noise-tested-at-harsher-levels-and-an-opt-in-suppressor)). Public mode does not offer it.
