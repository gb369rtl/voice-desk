# Voice Desk

A voice support agent: speech in, tool calls, speech out, and it stops talking the moment the caller interrupts. Every stage is my own code, so every stage's delay is something measured and explained.

- Audio both ways over one WebSocket, voice detection, partial transcripts while the caller is still speaking, and end-of-turn detection that reads the words as well as the silence.
- An agent with four tools that streams its answer, spoken sentence by sentence as each one is written.
- **Barge-in in two steps.** 200 ms of caller speech pauses playback at once. Words that are not just "uh-huh" then confirm the interruption; a cough or a backchannel resumes the answer where it stopped.
- **The agent remembers only what the caller heard**, down to the word.
- **Read-back is enforced in code.** No lookup runs on an order number until the caller has confirmed it as read back to them.
- Twenty scripted test calls, run in real time, timed from the caller's side.

The design is in [DESIGN.md](DESIGN.md). Measured results are in [RESULTS.md](RESULTS.md). Departures from the design, with the reasons, are [at the end](#departures-from-the-design).

## Try it offline, in a minute

Needs [uv](https://docs.astral.sh/uv/) (it installs Python 3.14 for you).

```sh
uv sync
uv run voice-desk serve            # then open http://127.0.0.1:8030 and press "Start a call"
```

With no speech models installed the server uses stand-in engines:

- **Voice detection:** loudness against an adaptive noise floor.
- **Speech to text:** what you type in the console stands in for what you said.
- **The agent's voice:** a voice-like tone. It is not speech.

The microphone still interrupts the agent, so barge-in works for real. The agent is a rule-based stand-in unless `--llm` names a model. Try "Where is my order? It's 4471", answer the read-back with "yes", then talk over the answer.

To run the twenty test calls, about ten minutes in real time:

```sh
uv run voice-desk measure          # writes results/calls-*.json and stores every call in data/calls.db
```

`voice-desk serve` then shows each of those calls, turn by turn, in its call log.

## With real speech models and a real model

```sh
uv sync --extra speech             # onnxruntime, faster-whisper, Piper, Kokoro
uv run voice-desk models list      # the files, their sizes, licences and sources
uv run voice-desk models fetch     # downloads them into models/
uv run voice-desk serve --engines local --llm anthropic:claude-haiku-5-5
```

The `local` engines are:

- **Voice detection:** Silero VAD (MIT), over onnxruntime.
- **Speech to text:** faster-whisper `small.en`, which downloads itself into `models/whisper` on first use.
- **The agent's voice:** a Piper voice (Piper is GPL-3.0-or-later).
- **End of turn:** `--turn smart-turn` uses Pipecat's Smart Turn v3 audio model (BSD-2) with a silence fallback, in place of the default silence-plus-text rule.

`--llm` takes `provider:model` for Anthropic, OpenAI, Gemini or OpenRouter, and reads the key from the environment (`ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, `GEMINI_API_KEY`, `OPENROUTER_API_KEY`). For the live voice loop I suggest Claude Haiku 5.5 rather than Opus 5.5. Opus 5.5 always thinks before it writes, which puts its first words too late for a conversation. Opus fits off the critical path, for example writing the hand-off summary.

## How a call works

1. **Audio in.** The browser records with echo cancellation on, requesting the strongest mode (`"all"`) and showing which mode it actually got. An AudioWorklet resamples to 16 kHz and sends 512-sample frames (32 ms).
2. **Voice detection.** Each frame gets a speech probability. 96 ms of speech opens a caller turn, keeping 300 ms of audio from before it was detected.
3. **Partial text.** While the caller speaks, the audio so far is transcribed again every 300 ms, and once more the moment they stop. Words that stay the same across two passes are shown as settled.
4. **End of turn.** The default rule waits 550 ms of silence when the words read as finished. It waits 1,400 ms when they trail off ("and", "so", "um", a comma).
5. **Cut-off recovery.** If the caller speaks again before the agent has said anything, the turn was ended too early. The agent's turn is undone, and the caller's turn reopens with all of its audio. This counts as a false cut-off.
6. **Low confidence.** If the final transcript's confidence is low, the agent asks the caller to repeat rather than guess.
7. **The agent.** It streams its answer. Each finished sentence goes straight to speech, and the audio is sent in numbered chunks. The moment a lookup starts, a bridge line ("Let me check that order.") is spoken while the tool runs.
8. **Read-back.** If the model asks to look up an order number, or a booking by name and date, that the caller has not confirmed, the tool does not run. The agent reads the value back digit by digit and waits. A "no, it's ..." starts the read-back again with the new number.
9. **Playback.** The browser reports which chunk is playing and how many samples have played.
10. **Barge-in.** While the agent speaks, a frame counts as the caller only if it is within 15 dB of the level of the audio being played (a double-talk check, the idea behind the Geigel detector). Echo left after echo cancellation is far quieter than that; a person talking over the agent is not. Gaps of up to 160 ms between words do not reset the count. 200 ms of caller speech sends `pause`. The interruption is then judged:
    - Real words, or 700 ms of talking, confirm it. The server sends `stop`, cancels the model's stream, trims the history to the words that were played, and the caller's interrupting speech becomes the start of their next turn.
    - A cough or an "uh-huh" sends `resume`, and the answer carries on from where it paused.
11. **Memory.** The history keeps only what was heard. A sentence cut off mid-way is kept up to the last whole word heard, marked `[the caller interrupted here]`.
12. **Hand-off.** `transfer` cannot be interrupted part-way, and it ends the call with a summary.
13. **Silence on the line.** After 8 s of nothing, one "Are you still there?". After 8 s more, a polite goodbye.
14. **Noise.** Three sounds that turn out to hold no words raise the detection threshold for the rest of the call.

Everything is stored in SQLite (`data/calls.db`): calls, turns (what was said, and what was heard), timings per stage, tool calls and events.

## The console

The "On Air" theme is a broadcast desk in brushed aluminium:

- **Channel strips.** Voice detection, speech to text (partial text in italics, settled text upright), the agent, text to speech and playback each have a strip, every one in its own stage colour.
- **On-air lamp.** It is lit while the agent's audio plays and goes off the instant the caller cuts in.
- **Broadcast log.** It shows each turn as text, read-backs marked. An interrupted answer has its unheard tail struck through and labelled "not heard". Under each answer, a timing bar shows the time to first audio stage by stage against the 1.5 s budget.
- **Readouts.** The header shows the last and the median time to first audio, and interruption to silence.
- **Call log.** It lists every stored call, with each turn's stage timings.

## The test calls and what is measured

[`calls.yaml`](src/voice_desk/calls.yaml) holds the 20 calls. Half include an interruption. Some have background noise or the echo of the agent's own voice, and others add coughs, backchannels, a pause in the middle of a sentence, misheard digits, a slow lookup, a failing tool, a booking, a question about returns, or a request for a person.

A simulated caller speaks each call into a real call session, frame by frame in real time. A simulated phone plays the agent's audio in real time and acknowledges it, as the browser does. Every number is taken where the caller is:

- **Time to first audio:** from the caller's last speech sample (known exactly, because the harness made the audio) to the phone starting to play the agent's first chunk. The server's stage timings are kept as well.
- **Interruption to silence:** from the first sample of the interrupting speech to the phone going quiet.
- **False cut-offs, missed barge-ins, false stops and false pauses**, and interruptions recovered by resuming.
- **Numbers:** how many were misheard, and how many wrong ones were acted on.
- **Calls completed:** the right order looked up and its status spoken, or a hand-off when one was expected.

## Tests

```sh
uv run pytest     # 23 tests, about 4 minutes: seven of them are whole calls in real time
```

## Layout

```
src/voice_desk/
  audio.py       frames, PCM, WAV                      sentences.py  the streaming sentence splitter
  engines/       vad.py, asr.py, tts.py, turn.py: the real engines and the stand-ins
  agent.py       the tool loop, read-back, keep_heard  desk.py       the four tools and their made-up data
  call.py        the call session                      store.py      calls, turns, timings, tool calls, events
  server.py      the WebSocket and the console          web/          console.html, onair.css, client.js, capture-worklet.js
  harness.py     the simulated caller and phone        calls.yaml    the 20 test calls
  policy.py      the rule-based stand-in agent          cli.py        serve, measure, models
  llm/           agentllm, vendored: Anthropic, OpenAI, Gemini, OpenRouter, streaming
```

## Departures from the design

1. **Python 3.14, not 3.15.** onnxruntime and ctranslate2 (faster-whisper's engine) have no Python 3.15 wheels yet.
2. **The speech engines are an optional extra, with stand-ins.** The project, its tests and the console run without model files. The stand-ins are a loudness detector, a scripted recogniser and a tone voice. Numbers measured with them measure the pipeline (turn detection, the agent loop, sentence streaming, playback, barge-in), not Silero, Whisper or Piper. RESULTS.md says which is which.
3. **Barge-in pauses first and decides second.** The design threw the answer away after 200 ms of speech. Here 200 ms pauses playback (still the interruption-to-silence time), and words confirm it. A cough or an "uh-huh" resumes, as current frameworks do. Otherwise any backchannel would kill the answer.
4. **History is cut at the word heard, not the sentence.** "Sentences whose audio was played" left a half-played sentence undefined.
5. **Three end-of-turn methods side by side.** These are silence alone, the design's silence-plus-text rule (the default), and Smart Turn v3, the audio model frameworks moved to in 2026, with a silence fallback because learned models can be too cautious. Smart Turn is wired in but not yet measured: its model file has not been fetched.
6. **Cut-off recovery is new.** When the caller keeps talking after the turn was ended, the agent's half-started turn is undone rather than answering half a question. The measurement counts these as false cut-offs.
7. **The bridge line is spoken at once.** The design said a holding line when a tool is slow. Saying it the moment a lookup starts fills the silence without guessing what "slow" is.
8. **Read-back is enforced in code, not left to the prompt.** "Wrong numbers acted on, which should be none" is then a property of the code, and the measurement tests it against deliberately misheard digits.
9. **Time to first audio is measured at the caller**, from the acoustic end of speech to audio playing. The design counted to the first audio sent. Both are recorded.
10. **No default real model.** The voice loop's first-words time decides the call's feel, so the model is a measured choice (`--llm`). Haiku 5.5 is suggested over Opus 5.5 for the reason above.
11. **Dropped the hosted-platform comparison sentence.** The design's "medians between 1.7 and 3.2 seconds" could not be traced to a published benchmark.
12. **A double-talk check was added.** The design relied on the browser's echo cancellation alone. The test calls showed that with the echo left after weak cancellation, the agent paused on its own voice about 50 times a call. Every pause was resumed, but playback stuttered. The server knows what it is playing, so it compares levels before counting a frame as the caller.
13. **The transport is a WebSocket, as designed.** WebRTC is the usual production choice for browser audio. On one machine a WebSocket is enough, and it keeps every byte visible.
