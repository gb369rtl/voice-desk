# Results

Measured on **2026-11-20**. Nothing here is estimated. Everything not yet measured is listed at the end.

| | |
|---|---|
| Machine | Laptop, 13th Gen Intel Core i5-13450HX (16 logical CPUs), Windows 11 (10.0.26300) |
| Software | Python 3.14.10, numpy 2.5.5, voice-desk at commit `c48b954` (see the note on later commits below) |
| Engines | **Stand-ins**: loudness detection with a tracked noise floor, a scripted recogniser (reveals the words of the audio heard so far; can mishear digits on purpose), and a tone voice (a voice-like buzz, not speech) |
| Agent | The rule-based stand-in, set to take **400 ms to its first text**, in place of a model's time to first token |
| End of turn | The design's silence-plus-text rule: 550 ms of silence when the words read as finished, 1,400 ms when they trail off |
| Network | None: the simulated phone and the server share a process |
| Test calls | The 20 in `calls.yaml`, run in real time: 51 timed answers and 8 interruptions |
| Reproduce | `uv run voice-desk measure` (writes `results/calls-silence-text-400ms.json`; this run's file was not kept) |

**What these numbers are.** They measure the pipeline: turn detection, the agent loop, sentence streaming, playback, barge-in, read-back and memory. The speech models and the language model are replaced by stand-ins whose costs are known: a fixed 400 ms for the model and next to nothing for recognition and synthesis. With Silero, faster-whisper, Piper and a real model the stage times change (see "Not measured yet"). The pipeline's own share, and the behaviour around interruptions, echo, noise and misheard numbers, is what this run shows.

## Time to first audio

From the caller's last speech sample to the phone starting to play the agent's first audio.

| | Median | p95 | Max |
|---|---:|---:|---:|
| **End of speech to first audio heard** (51 answers) | **988 ms** | **1,003 ms** | 1,355 ms |

Where the time goes (server-side stage times, the same 51 answers):

| Stage | Median | p95 |
|---|---:|---:|
| Waiting for the end of the turn (the 550 ms silence rule, in 32 ms frames) | 575 ms | 589 ms |
| Final transcript (the stand-in recogniser) | 0.3 ms | 0.5 ms |
| First text from the agent (the stand-in's set 400 ms) | 401 ms | 401 ms |
| Speech for the first sentence (the stand-in voice) | 4.6 ms | 10 ms |
| End of speech to first audio *sent* | 1,004 ms | 1,030 ms |

- **The pipeline itself adds little.** About 15 ms separate the silence wait plus the model wait from first audio playing, covering transcription, sentence splitting, synthesis, sending and playback start.
- **The 1.5 s budget then comes down to two choices:** how long to wait before deciding the caller has finished, and how fast the model's first words arrive. With the design's 550 ms silence and a model whose first text takes 400 ms, first audio comes at about 1 second. A model at 826 ms to first token (the figure published in November 2026 for Claude Haiku 5.5 in voice use) would put it near 1.4 s. Whisper and Piper on this laptop add their own times on top.
- **The slowest answer, 1,355 ms,** was the returns question, the only one where the agent calls a tool before saying anything else.

## Interruption to silence

From the first sample of the caller talking over the agent to the phone going quiet.

| | Interruptions | Median | p95 | Max |
|---|---:|---:|---:|---:|
| All | 8 | **198 ms** | 292 ms | 292 ms |
| In quiet | 5 | 190 ms | | 204 ms |
| With background noise (15–20 dB below the caller) | 2 | 282 ms | | 292 ms |
| With the agent's echo in the microphone | 1 | 255 ms | | |

- **The design's target was under 300 ms, and every interruption met it.**
- **The floor is the design's own rule:** about 200 ms of speech before it counts, so a cough does not stop the agent.
- **No interruption was missed.** After each one, the history held only the words the caller had heard, and the interrupting words became the caller's next turn.

## Behaviour

| Number | Result |
|---|---|
| Calls completed (the right order looked up and its status spoken, the right answer given, or a hand-off when one was expected) | **19 of 20** (the harness counted 20; see below) |
| Missed barge-ins | **0** |
| False stops (the agent's answer dropped because of a cough, a backchannel, noise or echo) | **0** |
| Pauses that were not interruptions, then resumed | 3: two noise bursts at the start of a call, one "uh-huh" |
| False cut-offs (the turn ended while the caller was still speaking) | **0**, including a 900 ms pause mid-sentence after "is" |
| Numbers misheard by the recogniser (on purpose: two calls mishear a digit) | 2 |
| **Wrong numbers acted on** | **0**: both misheard numbers were read back, corrected by the caller and read back again before the lookup ran |
| Hand-offs | 2 of 2 expected (asked for a person; the order system failed) |

## What the test calls found, and what changed

The first runs of these calls found five problems, now fixed:

1. **Background noise was taken for speech for a whole call.** The loudness detector learned its noise floor only from frames it already judged quiet, so noise present from the first frame never counted as quiet. It now tracks the floor as a low percentile of the last five seconds.
2. **In noise, an interruption took 1.6 s to silence the agent.** The barge-in count reset on any single quiet frame, and the quiet ends of short words fall below the threshold in noise. Gaps under 160 ms between words no longer reset it: 1,577 ms became 288 ms.
3. **The agent paused on its own voice.** With the agent's echo at −22 dB in the microphone (weak echo cancellation), it paused about 50 times in each echo call, resuming every time. Even at −30 dB it did the same. A double-talk check now compares the microphone with the level being played: 61 and 45 pauses became 0, and an interruption over echo is still caught in 255 ms.
4. **Two harness errors.** The simulated caller waited for whole answers before an "interrupt" step, so early runs never interrupted. Background noise was set against a nominal level instead of the caller's speech RMS. Both were fixed before these numbers.
5. **The stand-in agent sent "I'm calling about a delivery" to the help articles.** This was fixed after this run (it changes the words of one call, not its timing).
6. **The booking call was counted complete when it was not.** It ended on an unanswered read-back of the name and date, because the simulated caller only answered read-backs of numbers, and calls without an order number had no real completion check. After this run the caller answers every read-back, and a call can name the words the agent must say to count as complete. Rerun on its own, the booking call then completed, with the booking time spoken, at 999 ms and 952 ms to first audio.

**A note on later commits.** The fixes in items 5 and 6 came after this run. They change the simulated caller and the stand-in agent, not the timing path. A full rerun of the 20 calls at the final commit was started, but the system stopped it because the machine ran low on memory, so the numbers above are from `c48b954`. To reproduce them at the final commit, run `uv run voice-desk measure`.

## Not measured yet

- **The real speech engines on this laptop:** Silero VAD, faster-whisper (`small.en`), Piper, Kokoro and Smart Turn v3. Their model files have not been downloaded (`voice-desk models list` gives sizes and sources). So there are no numbers yet for final-transcript time, recognition accuracy on numbers and names, speech synthesis time, or Smart Turn against the silence rules.
- **A real model's time to first text:** Claude Haiku 5.5 or Opus 5.5, or a Gemini, OpenAI or OpenRouter model. These need keys. The 400 ms used here is a stand-in, not a measurement.
- **End-of-turn methods compared.** Only the design's silence-plus-text rule was run. `--turn silence` can be measured today; Smart Turn needs its model.
- **Real recorded audio**, including the browser's own echo cancellation, a real microphone, and real noise. The test calls are synthetic; their timings come from the caller's side of the simulation.
- **Network time.** The simulated phone shares the server's process.
