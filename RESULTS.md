# Results

Three sets of runs of the twenty scripted test calls: two on a Windows laptop (2026-11-20 and 2026-11-25) and one on a Linux server with real models (2026-11-27, Run 3 below). On 2026-11-28 the twenty calls were run again on the server, for correctness counts only, before and after a fix for the agent's own echo ([below](#the-echo-that-stopped-the-greeting-found-and-fixed-2026-11-28)). On 2026-11-30 the public-mode container was timed and its memory measured under a two-CPU limit, on the x86 server and on an ARM64 runner, an approximation of the shared server ([below](#public-mode-on-two-cpus-an-approximation-2026-11-30)). On 2026-12-01 the claim check and the writes were checked offline ([below](#the-claim-check-and-the-writes-offline-2026-12-01)). On 2026-12-05 the regression gate was run over the recorded results ([below](#the-gate-over-the-recorded-runs)), and the desk was tried against babble, TV and street noise, with and without a noise suppressor ([below](#noise-and-noise-suppression-2026-12-05)). Nothing here is estimated: every number below was measured, with the date, the engines, the agent and the machine it was measured on.

| | Run 1: stand-in engines | Run 2: real speech engines |
|---|---|---|
| Measured | 2026-11-20 | 2026-11-25 |
| Engines | loudness detection, a scripted recogniser, a tone voice | Silero VAD, faster-whisper `base.en` (CPU, int8), Piper `en_US-lessac-medium` |
| Agent | rule-based stand-in, 400 ms to first text | rule-based stand-in, 400 ms to first text |
| End of speech to first audio heard, median / p95 | **988 ms** / 1,003 ms (51 answers) | **1,279 ms** / 1,723 ms (49 answers) |
| Interruption to silence, median / max | **198 ms** / 292 ms (8) | **193 ms** / 289 ms (8) |
| Calls completed | 19 of 20 | 19 of 20 |
| False stops / missed barge-ins | 0 / 0 | **1** / 0 |
| Wrong numbers acted on | 0 | 0 |

Neither run used a real language model: the agent is the rule-based stand-in with a fixed 400 ms wait standing in for a model's time to first text. Neither run includes network time.

## Run 3: the Linux server, alone on the machine, with real models, 2026-11-27

The twenty test calls in eight configurations, one after another with nothing else running, on the Linux server (AMD EPYC 9J14, 8 logical CPUs, 31 GB, no GPU), Python 3.14.10, onnxruntime 1.32.0, faster-whisper 1.2.1, Piper 1.8.0. The model runs went through a local proxy that priced every call; all of voice-desk's model calls on 2026-11-27 cost $0.33. The raw results are in [results/2026-11-27-server/](results/2026-11-27-server/).

| Engines | Agent | First audio after the caller stops, median / p95 | Model's first text, median / p95 | Interruption to silence, median (8) | Calls completed |
|---|---|---:|---:|---:|---:|
| stand-in | rule-based, 400 ms | **992** / 995 ms | 400 ms | 193 ms | 20 of 20 |
| stand-in | **Claude Haiku 5.5**, effort low | **1,364** / 2,005 ms | 775 / 1,416 ms | 193 ms | 20 of 20 |
| stand-in | **Claude Opus 5.5**, effort low | **1,504** / 2,496 ms | 911 / 1,857 ms | 193 ms | 19 of 20 |
| stand-in | Claude Opus 5.5, its default effort | 1,539 / 2,501 ms | 942 / 1,910 ms | 192 ms | 20 of 20 |
| real (Silero, Whisper base.en, Piper), silence + text | rule-based, 400 ms | 1,056 / 1,185 ms | 400 ms | 224 ms | 19 of 20 |
| real, Smart Turn v3.2 | rule-based, 400 ms | 1,076 / 1,282 ms | 400 ms | 208 ms | 19 of 20 |
| real, silence only | rule-based, 400 ms | 1,090 / 1,184 ms | 400 ms | 209 ms | 20 of 20 |
| real, silence + text | **Claude Haiku 5.5**, effort low | **1,377** / 2,272 ms | 760 / 1,437 ms | 209 ms | 20 of 20 |

In every configuration: no interruption was missed, no wrong number was acted on, and no false stop as the test counts them, after a cough or a backchannel (but see the echo, below). Numbers misheard: 2 in each stand-in run (the scripted recogniser mishears on purpose in the two misheard-number calls), 0 with Whisper.

**How "completed" was counted.** The booking call failed in all eight runs. In five (the four on the stand-in engines, and Smart Turn) the cause was a bug introduced earlier the same day, when numbers began to be spelled out digit by digit before speech: a booking's read-back is a name and a date, spelling it raised, and the caller heard nothing. In the other three, on the real engines, Whisper misheard the name first ("a booking and a pre-assure", "and a pre-asshot"), so no read-back was reached: the rule-based agent said it did not know, and Haiku 5.5 asked for the name. The bug is fixed (`fix(voice): speak a booking's read-back again`) and the booking call was then run again alone in each configuration ([booking-after-fix/](results/2026-11-27-server/booking-after-fix/)); the column above counts that re-run in place of the broken one. In that re-run Opus 5.5 said the time as "ten thirty in the morning", which the test caller first scored as wrong because it looked for "10:30 am"; it now accepts the usual spoken forms, and the Opus booking calls were re-run once more. The remaining failures:
- **Opus 5.5 at low effort, interrupt-with-echo:** the caller cut in with "Can it come tomorrow instead?"; the desk has no way to move a delivery, and Opus handed the call to a person with a hand-off record, as its prompt says to. The test counts a transfer as not completed.
- **Real engines with the rule-based agent, silence + text and Smart Turn:** Whisper misheard the booking question, and the rule-based agent said it did not know rather than guess, and offered a person. With Haiku 5.5 as the agent on the same engines, the booking call completed.

**The echo stopped the greeting (found on 2026-11-28, reading the calls back for the replay pages).** On the real speech engines the agent's own echo stopped its greeting in 7 of the 8 echo calls (`echo-on-the-line` and `interrupt-with-echo` in the four runs; only `interrupt-with-echo` with silence + text and the rule-based agent was spared). Whisper wrote the echo as words ("report desk.", "Support desk.", "assistant."), the double-talk check did not hold it back at the start of the call, and the greeting stopped after "support desk" or after "I'm an AI assistant"; in the five that stopped before the disclosure had played, the next answer said it instead. The test counts a false stop only after a cough or a backchannel, so the "no false stop" above leaves these out. On the stand-in engines the echo paused nothing. The calls themselves are in the call log and on the [replay pages](https://gb369rtl.github.io/voice-desk/). The cause was found and fixed the next day: see [The echo that stopped the greeting](#the-echo-that-stopped-the-greeting-found-and-fixed-2026-11-28), where the echo stopped no greeting in 8 echo calls after the fix.

**What this shows:**
- **A real model costs about 370 to 550 ms of first audio at the median** over the 400 ms stand-in, almost all of it the model's own time to first text. **Opus 5.5 is slower than Haiku 5.5, but by about 140 ms at the median and 490 ms at p95** (effort low); at its default effort Opus adds another 35 ms at the median. The README's choice of Haiku 5.5 for the live voice now rests on these numbers.
- **The p95 is the problem:** 2.0 to 2.5 seconds with a real model, against about 1 second with the stand-in. One slow model turn in twenty is felt on a call.
- **Turn detection:** silence + text (the default) cut nobody off; Smart Turn v3.2 and silence alone each cut off the mid-sentence pause once (in the "mid-sentence-pause" call). Smart Turn is measured here on synthetic speech, which is not what it was trained on.
- **Interruptions** went quiet in 192 to 224 ms in every configuration, with none missed.
- **One false pause in every run,** in backchannel-then-interrupt: the caller's "uh-huh" paused the answer, which then resumed, as designed.

## The echo that stopped the greeting: found and fixed, 2026-11-28

Correctness counts only. The twenty test calls on the Linux server (AMD EPYC 9J14, 8 logical CPUs, 31 GB, no GPU, Linux 7.0.0-1013-oracle), Python 3.14.10, onnxruntime 1.32.0, faster-whisper 1.2.1, Piper 1.8.0, numpy 2.5.5, on the real speech engines: Silero VAD, faster-whisper `base.en` (CPU, int8), Piper `en_US-lessac-medium`, the caller the Piper voice `en_GB-alan-medium`, the silence + text end of turn. The agent is the rule-based stand-in with its 400 ms wait. **No model was called**: the echo is in the audio path, not in the model. **Other work was running on the machine, so no times from these runs are reported**; the result files hold the times the harness took, and they are not measurements. The raw files are in [results/2026-11-28-echo/](results/2026-11-28-echo/): `unchanged/`, `before/` and `after/` are the three columns of the table below, and in the last two, `echo-repeat-1` to `-3` hold the two echo calls run three times more. They were written by `uv run --extra speech voice-desk measure --engines local --out results/2026-11-28-echo/after` (and `--only echo-on-the-line,interrupt-with-echo` for the repeats).

**Why the echo got through.** The double-talk check compared each microphone frame with the level of the one 200 ms chunk of the agent's audio that the phone said it was playing at that moment. An echo reaches the microphone a little after its audio has played. So where a loud chunk was followed by a quieter one (a word's tail, the pause that closes a sentence), the echo of the loud chunk was compared with the quiet one and passed for the caller; and while the next sentence was still being synthesised there was no level to compare with at all. Traced frame by frame on the greeting, the echo reached 192 ms of "caller" speech at a change of chunk, one 32 ms frame short of the 200 ms that pauses playback. When it went over, Whisper wrote the echo as words and the greeting stopped.

**Why only the greeting, and why it came and went.** In the test calls only the greeting's echo was late. The simulated phone's clock ran from the moment it was created, so when the line opened it played at once all the greeting the session had spent synthesising, and from then on the greeting's echo trailed playback by 100 to 150 ms (traced on this server). Every later answer was synthesised with the line open, so its echo had no delay and was held back. It is the same cause in both echo calls. Whether a greeting went over the 200 ms depended on the machine's speed, which may be why the laptop's run of 2026-11-25, with a shorter greeting, showed none.

**What changed.**
- **The test calls** (`d0e6b71`). The phone starts playing when the line opens, and an echo call states its echo path's delay: the two in `calls.yaml` send the echo 150 ms after its audio plays, for the greeting and every answer alike. A false stop is now any stop that no interruption caused, the agent's own echo included.
- **The check** (`2aa05ec`). Each frame is also compared with the loudest chunk played in the last 500 ms, and playback pauses only once at least 96 ms of the caller's 200 ms has passed that comparison too. An echo alone does not; a caller does within their first syllables, and the 200 ms is still counted against the chunk playing, as before. Comparing with the loudest chunk alone was tried first: it held the echo back, but let a caller's quieter first syllable after a loud word of the agent's no longer count.

| | Unchanged code and test calls (`6c32d23`) | 150 ms echo path and the new count, check unchanged (`d0e6b71`) | After the fix (`2aa05ec`) |
|---|---:|---:|---:|
| False stops in the twenty calls, counted as now | **2** (counted then: 0) | **18** | **0** |
| of them, the agent stopped by its own echo | 2: both greetings | 18: 2 in `echo-on-the-line`, 16 in `interrupt-with-echo` | 0 |
| The two echo calls three times more: echo stops | | 32, 24, 26 | 0, 0, 0 |
| Greetings stopped by the echo, all echo calls | 2 of 2 | 5 of 8 | **0 of 8** |
| Interruptions caught (and missed) | 8 of 8 (0) | 8 of 8 (0) | **8 of 8 (0)** |
| Wrong numbers acted on | 0 | 0 | **0** |
| Calls completed | 19 of 20 | 19 of 20 | 19 of 20 |

- **With the echo late on every answer, the old check let the agent stop itself again and again**: the echo's words ("anytime.") became a caller turn, the reply's own echo stopped the reply, and so on, 17 stops in one call. On a real line every answer's echo comes back late, not only the greeting's.
- **After the fix the echo stopped nothing and paused nothing** in the 8 echo calls, and the interruption over the echo still stopped the agent in each of the four.
- **A caller's "wait" still stops the agent, and a backchannel still resumes it.** In the twenty calls after the fix, "Wait, I want to ask about returns." and "Hang on, can I get a refund instead?" stopped the answer, and in `backchannel-then-interrupt` the caller's "uh-huh" (written "Aha") paused it and it resumed, the one false pause, as in every run above, before "Never mind" stopped a later answer. That a spoken "no" stops it and "uh-huh" does not is held by `test_backchannel.py`, which passes.
- **The call not completed is the booking call** in every column: Whisper misheard the booking question ("a booking and a pre-asshot", then "a booking and a Priya Shah" for "a booking under Priya Shah"), and the rule-based agent said it did not know rather than guess, as in Run 3.

**What this does not show.** The test calls have one echo level (22 dB below the agent's voice) and one echo delay (150 ms). With the browser's acknowledgements every 100 ms, the 500 ms window allows for an echo up to about 400 ms late; a longer one (some Bluetooth headsets) is not covered, and no real device, room or browser echo cancellation was measured. The speech is synthetic. The replay's echo call is the recording of 2026-11-27 and stays as it was recorded; its note says it was fixed afterwards.

## Public mode on two CPUs, an approximation, 2026-11-30

The desk as the shared server will run it: the image (built from `ab2591f`) in public mode, in a container limited to `--cpus 2 --memory 1.5g`, called over its WebSocket by `voice-desk dial`, the scripted caller, which sends the caller's audio in real time and plays the answers in real time, as the browser does. The server will be a 2-vCPU ARM64 (Graviton) machine; this is the x86 Linux build server (AMD EPYC 9J14, 8 logical CPUs, 31 GB, Linux 7.0.0-1013-oracle) with the container held to two CPUs' worth of time, so it **approximates** the server and does not measure it. Engines: Silero VAD, faster-whisper `base.en` (CPU, int8, two threads), Piper `en_US-lessac-medium`, the silence + text end of turn; the agent is public mode's no-key agent, the rule-based stand-in, with no wait before its first text (so the model's share is nil here). The caller is the Piper voice `en_GB-alan-medium` on the same machine, over localhost: no network. **Other work was running:** other agents were building and testing their projects on the machine (load average 3.7 at the start, 2.9 at the end, of 8 CPUs), and one other project's container was running when the calls began. The raw files are in [results/2026-11-30-public/](results/2026-11-30-public/).

Each call: the greeting, "Where is my order? It's 4471." (the read-back), "Yes, that's right." (the order's status), "How do returns work?" (the article), "Can I talk to a person, please?" (the hand-off, which ends the call). Five calls, one after another.

| | |
|---|---:|
| End of speech to first audio heard, at the caller (20 answers) | **1,280 ms** median, **1,473 ms** p95, 1,568 ms max |
| The server's stages, medians: end of turn / final transcript / speech / first audio heard | 576 / 690 / 93 / 1,344 ms |
| Memory idle, 10 s after the start (`docker stats`; the cgroup's `memory.current`) | **341 MiB**; 358 MB |
| Memory at peak, during the calls (`docker stats` every 0.5 s; the cgroup's `memory.peak`, page cache included) | **609 MiB**; 654 MB |
| `docker start` to `/healthz` 200, three times | **2.13, 2.11, 2.10 s** |
| Calls ended as scripted (handed off) | 5 of 5 |

**The same five calls on ARM64.** CI's arm64 job, started by hand with `measure` on (run 46412428878), built the image for `linux/arm64` on GitHub's arm64 runner (Ubuntu 24.04, 4 CPUs, Arm Neoverse-N2), started it in public mode limited to `--cpus 2 --memory 1.5g`, and ran the same five calls from the runner itself. A Graviton2 server's cores are Neoverse-N1, an older design than these, so this too approximates the server and does not measure it. Nothing else of this project ran on the runner. The raw files are `dial-arm64-cpus2.json` and `container-arm64.txt` in the same folder.

| | x86 build server, 2-CPU limit | ARM64 runner (Neoverse-N2), 2-CPU limit |
|---|---:|---:|
| End of speech to first audio heard (20 answers), median / p95 / max | 1,280 / 1,473 / 1,568 ms | **1,889 / 2,081 / 2,592 ms** |
| Server stages, medians: end of turn / final transcript / speech | 576 / 690 / 93 ms | 576 / **1,069** / 164 ms |
| Memory idle / at peak (cgroup peak, page cache included) | 341 MiB / 654 MB | 316 MiB / 782 MB |
| `docker start` to `/healthz` 200 | 2.1 s | 2.2 s |
| Image size | 1.57 GB | 0.91 GB |

**What it shows.**
- **On ARM the final transcript takes over a second**, 1,069 ms at the median against 690 ms on the x86 server, and first audio comes 1.9 s after the caller stops with the rule-based stand-in, over the 1.5 s budget before any model. With Claude Haiku 5.5's time to first text (775 ms median in Run 3) a call on such a server would wait about 2.7 s. The lever is Whisper on two CPUs (see the next point), not the pipeline: end of turn, speech and playback add the same as on x86.
- **The final transcript is the slow stage on two CPUs**: 690 ms at the median, against 80 to 270 ms in a browser call the same afternoon with the server on all eight CPUs. Every Whisper pass encodes a 30-second window, padded, so a pass over two seconds of speech costs nearly as much as one over thirty, about a second of two CPUs; partial passes keep it busy while the caller talks, and the pass that covers the end of speech finishes well after the 550 ms silence wait. A model adds its own time to first text on top (775 ms median for Claude Haiku 5.5 in Run 3), which would put first audio at about 2 s.
- **Memory is far under the 1.3 GB target**: 609 MiB at peak, 341 MiB idle, with the models loaded.
- **A start is quick enough for a server that starts the desk on the first request**: about 2.1 s to a healthy `/healthz` with the models in the image.
- Two earlier runs the same afternoon, while more of the other projects' containers were running, gave 1,376 and 1,536 ms medians over 15 answers each; in those the scripted caller left out the "yes" (it looked for the read-back in the last sentence only, fixed since), so each call had three timed answers, not four. The second of them also tried spacing Whisper's partial passes to at most half its time; it did not help, and was taken out. How far apart the three medians are is a measure of the machine being shared.

**What it does not show.** Neither machine is the server: a t4g.small's Graviton2 cores are older than the runner's, so its times may be longer still, and its memory is shared with the other hosted apps. No phone line, no network between caller and desk, and no real model are in these numbers.

**The visitor's key, once, with a real model.** One call through the same path on Claude Haiku 5.5, after the above: the public desk (on the same machine, as a process, all eight CPUs) sent the caller's key to the budget gate in Anthropic's place, which checked it with the model list and passed five model requests on with the real key. The call ran as scripted (the read-back, the lookup, the returns article from search_articles, the hand-off), and the desk counted 5 requests, 6,661 input tokens (5,113 of them cache reads and 1,532 cache writes) and 325 output tokens: **$0.00041**, against the page's estimate of about $0.0003 for a short call of four requests; the gate's ledger charged $0.0004. The model's first text took 911, 553 and 541 ms. One call is a smoke test, not a measurement.

Commands, from the project folder (the container on 127.0.0.1:8030):

```sh
docker build -t voice-desk:dev .
docker run -d --name vd-live -p 127.0.0.1:8030:8030 -e PUBLIC_MODE=1 --cpus 2 --memory 1.5g voice-desk:dev
uv run --extra speech voice-desk dial ws://127.0.0.1:8030/ws --calls 5 --out results/2026-11-30-public/dial-x86-cpus2.json
docker exec vd-live cat /sys/fs/cgroup/memory.peak
```

## Public mode again, after the market-gap round, 2026-12-05

The same measurement as [2026-11-30](#public-mode-on-two-cpus-an-approximation-2026-11-30), on the image built from `main` after the round (`081e147`: the claim check and writes, the masked call log, MCP tools and local models, which public mode never starts, the regression gate, and the noise tools and DTLN's two files, 4 MB, which public mode never loads): `docker run -e PUBLIC_MODE=1 --cpus 2 --memory 1.5g` on the x86 build server (AMD EPYC 9J14, 8 logical CPUs), called over its WebSocket by `voice-desk dial`, five scripted calls one after another, all five ended as scripted (handed off). The raw output is in [results/2026-12-05-public/container.txt](results/2026-12-05-public/container.txt). The machine was quiet while it ran (load average 0.71, 0.62, 1.03 at the end; nothing else was running in a container), but it is shared, so the first-audio times of these calls are not published here (not measured yet, shared machine).

| | 2026-11-30 | 2026-12-05 |
|---|---:|---:|
| Memory idle, 10 s after the start (`docker stats`; the cgroup's `memory.current`) | 341 MiB; 358 MB | **337 MiB**; 354 MB |
| Memory at peak, highest `docker stats` sample over the five calls (every 0.5 s); the cgroup's `memory.peak`, page cache included | 609 MiB; 654 MB | **692 MiB**; **739 MB** |
| `docker start` to `/healthz` 200, three times | 2.13, 2.11, 2.10 s | **3.38** (the first start after the container was created), **2.08, 2.08 s** |
| Image size | 1.57 GB | 1.58 GB |

**What it shows.**
- **Idle memory is the same**, 337 MiB against 341: nothing this round added loads at start in public mode.
- **The peak is 83 MiB (14%) higher** than on 2026-11-30, 692 MiB against 609, and 739 MB in the cgroup against 654. Which of the round's changes, if any, did it, or whether it is the spread between runs (the ARM64 run of the 30th peaked at 782 MB), is not known: the claim check and the call-log masking add work per call, and no run was repeated. It is still about half of the 1.5 GB limit. A deploy kit that budgets by measured peak should use the larger: **about 0.75 GB** on x86 and **about 0.83 GB** on ARM64 (below).
- **The first start of a container is slower** (3.4 s against 2.1): its files were not yet in the page cache.
- **On GitHub's ARM64 runner** (the on-demand step of CI run 47543477476, on `main` at `765e1f4`; the runner is now Ubuntu 24.04 with 4 Arm Neoverse-V3 CPUs, a newer design than the Neoverse-N2 of 2026-11-30, so the two runs differ in the machine as well as the code): the same image built for `linux/arm64`, limited to `--cpus 2 --memory 1.5g`; image 911 MB; `docker start` to `/healthz` 200 in 1.61 s; idle memory 316 MiB; five scripted calls from the runner, all ended as scripted (handed off): end of speech to first audio **1,696 ms median, 1,888 ms p95** over 20 answers, and the cgroup's `memory.peak` **828 MB** (782 MB on 2026-11-30, 316 MiB idle then too). A GitHub runner is not this shared server, so its times are published; it is still not the 2-vCPU Graviton.

**Journeys in a browser.** With Chromium's microphone fed by the scripted caller ([`tests/journey.py`](tests/journey.py)), a whole call against this container, desktop and at 390 px wide: the greeting, the read-back, a "yes", a barge-in over the answer, a question about returns, and the hand-off, with the transcript in "Your calls" and the hand-off record masked ("order [number ending 71]"); no console error, page error or failed request in either. The page's screenshots (the desk and the landing page, desktop and 390 px) show no clipped or overlapping text.

## The claim check and the writes, offline, 2026-12-01

The check that no action is claimed without a tool result, and the writes that cannot happen twice ([README](README.md#bookings-and-no-action-claimed-without-a-tool-result)), checked offline by [`tests/test_claims.py`](tests/test_claims.py) on the Linux server (no model, no timing): `uv run pytest tests/test_claims.py`.

| What was checked | Result |
|---|---|
| Sentences that claim an action (booked, cancelled, changed, sent, refunded, transferred, "all done"), each worded as a model might | 31 of 31 caught, each as the right action (16 when first checked; 15 sentences were added with the gate) |
| Sentences that claim nothing: questions, negations, the future, conditions, reported speech, an order's own status, the desk's own read-back and hand-off lines | 0 of 30 caught (0 of 16 when first checked) |
| The line said in place of a claim, for each action and each case (none done, waiting for a yes, failed, no tool for it) | none of the 28 is itself a claim |
| Scripted models that claim a booking no tool made, a booking before its read-back, after a failed write, after a refused write, or an action no tool can do | every claim replaced, counted as a claim blocked, and the model's history brought in line with what was said |
| A booking claimed after the write ran, or after a lookup found it | spoken as written: nothing blocked |
| A second yes; a retry after a lost reply; the same booking asked for on a second call; a slot held for another call; a hold that lapsed while another caller booked; book, cancel, book again | one booking each time, and the last books again |

These count what the check does with sentences a test wrote. How often a real model claims an action no tool ran on a call is not measured yet (below).

## The gate over the recorded runs

The regression gate ([README](README.md#a-regression-gate-for-ci)) read result files already in this repository, with its default limits. No new call was made: this counts what the recorded runs hold, by `voice-desk gate --results <file>` on each. Every file is a run of the twenty test calls.

| Run (result files) | Gate | What failed |
|---|---|---|
| Before the echo fix, 2026-11-28 (the test calls counting the echo, the old check): the run and its three repeats, real engines | **fail**, all four | `false_stops` and `echo_false_stops`: 18, 32, 24 and 26 |
| After the echo fix: the run and its three repeats, real engines | **pass**, all four | |
| The same day's first run, with the test calls as they were, which did not count the echo | pass | it could not see the echo: the failure was there and the count was not |
| Run 3, 2026-11-27, the eight files as first written (stand-in and real engines; rule-based, Haiku 5.5, Opus 5.5) | 5 pass, 3 fail | `false_cutoffs` 1 in the run with silence alone and the one with Smart Turn v3.2, both in `mid-sentence-pause`, as Run 3 says; `completed` 18 for Opus 5.5 at low effort (the hand-off it made in `interrupt-with-echo`, and the booking bug of that day) |

The gate fails the echo regression that the test calls only began to count on 2026-11-28: before the fix it fails every run, after it every run passes. The Run 3 files are those first written, before the booking call was run again alone (`booking-after-fix/`, one call each, which is too few to gate); the gate allows one call in twenty not to complete, so the booking bug of that day, which failed one call in each run, passes it, and only Opus's second failure does not.

The claim check over [`claims.EXAMPLES`](src/voice_desk/claims.py): 31 sentences that claim an action, each caught as the right action, and 30 that claim nothing, none caught (`uv run pytest tests/test_claims.py`).

How long a gate run takes in CI, and on a runner, is not measured yet.

## Noise, and noise suppression, 2026-12-05

Nine of the twenty test calls (`order-status,order-asked-for-number,mid-sentence-pause,booking,interrupt-wrong-number,interrupt-early,interrupt-late,backchannel-then-interrupt,cough-during-answer`) on the real engines (Silero VAD, faster-whisper `base.en`, Piper; the caller is Piper `en_GB-alan-medium`; the rule-based agent, 400 ms to first text), with each kind of noise at each level in place of the calls' own, once with the microphone as it is and once with DTLN in front of the voice detector and Whisper (`--denoise dtln`). The noise is synthetic (README, [Noise](README.md#noise-tested-at-harsher-levels-and-an-opt-in-suppressor)); its level is its RMS under the RMS of the caller's speech while it sounds. One run of nine calls for each setting, at commit `1cdf8f4` (the code of `gb/noise-suppression`, which later changes only documentation and help text), on the Linux server (AMD EPYC 9J14, 8 logical CPUs, Linux 7.0.0-1013-oracle, Python 3.14.10, onnxruntime 1.32.0, faster-whisper 1.2.1, Piper 1.8.0) **while other projects' work was running on it**: the load average at the start of the runs was 2.2 to 5.6. So counts only: no timing is reported (not measured yet, shared machine). The raw results are in [results/2026-12-05-noise/](results/2026-12-05-noise/), the commands in `results/2026-12-05-noise/matrix.log`.

| Noise | dB under caller | DTLN | Calls completed | False stops | False pauses | False cut-offs | Missed barge-ins | Numbers misheard | Wrong numbers acted on |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| none added |  | off | 8 of 9 | 0 | 1 | 0 | 0 | 0 | 0 |
| none added |  | on | 8 of 9 | 0 | 1 | 0 | 0 | 0 | 0 |
| white | 5 | off | 8 of 9 | 1 | 1 | 1 | 0 | 2 | 0 |
| white | 5 | on | 6 of 9 | 2 | 1 | 1 | 0 | 2 | 0 |
| street | 10 | off | 8 of 9 | 0 | 1 | 0 | 0 | 0 | 0 |
| street | 10 | on | 8 of 9 | 1 | 1 | 0 | 0 | 0 | 0 |
| street | 5 | off | 8 of 9 | 1 | 1 | 0 | 0 | 0 | 0 |
| street | 5 | on | 8 of 9 | 6 | 1 | 1 | 0 | 1 | 0 |
| street | 0 | off | 7 of 9 | 1 | 1 | 0 | 0 | 2 | 0 |
| street | 0 | on | 5 of 9 | 11 | 1 | 4 | 0 | 10 | 0 |
| babble | 10 | off | 5 of 9 | 30 | 1 | 0 | 0 | 1 | 0 |
| babble | 10 | on | 0 of 9 | 12 | 0 | 7 | 3 | 1 | 0 |
| babble | 5 | off | 0 of 9 | 17 | 1 | 16 | 3 | 1 | 0 |
| TV | 5 | off | 0 of 9 | 9 | 0 | 0 | 4 | 0 | 0 |
| TV | 5 | on | 0 of 9 | 9 | 0 | 0 | 4 | 0 | 0 |

Not run: babble at 5 dB with DTLN, and babble at 0 dB, either way: at 10 dB with DTLN no call completed, and at 5 dB without it none did, so they were left out to save hours of machine time.

**Read it with these in mind.**
- **The booking call fails in every run, quiet ones included** (Whisper `base.en` mishears the name, as in Run 3), so 8 of 9 is the quiet-room figure, and what a noise does is the distance from 8.
- **One run per setting.** The same three settings run a second time ([results/2026-12-05-noise-repeat/](results/2026-12-05-noise-repeat/)) gave white noise 5 dB under, DTLN off: 8 then 8 of 9 completed, 1 then 0 false stops, 2 then 0 numbers misheard; white noise 5 dB under, DTLN on: 6 then 7 of 9 completed, 2 then 0 false stops, 2 then 4 numbers misheard; street noise 5 dB under, DTLN on: 8 then 8 of 9 completed, 6 then 0 false stops, 1 then 1 numbers misheard. A difference of one or two calls, or a few false stops, between two settings is not a finding; the differences at street 0 dB and babble 10 dB are larger than that, and were seen once each.
- **The read-back held in every run**: no wrong number was acted on in any of the 18 runs (15, and the 3 repeats), including the one with 10 numbers misheard (street 0 dB, DTLN on): a misheard number was never looked up as if the caller had said it.
- **Quiet and moderate noise**: with white noise 5 dB under, and street noise 10 and 5 dB under, eight of nine calls complete without DTLN, as in a quiet room; at street 0 dB seven, with two numbers misheard.
- **People talking behind the caller is the failure**: babble 10 dB under the caller, 30 false stops (2 to 4 in every call) and five calls completed; at 5 dB, none, with 17 false stops and 16 false cut-offs. A television 5 dB under: none completed, 9 false stops, 4 missed barge-ins. The voice detector hears speech, and speech is what these noises are.
- **DTLN did not help in any setting.** With nothing added it changed nothing. With white noise 5 dB under, and street noise 10 and 5 dB under, its runs differ from the plain ones by no more than two runs of one setting differ from each other (see the repeats). In the two hardest settings it was worse, in the one run each: street noise 0 dB, 5 of 9 completed against 7, 11 false stops against 1, 10 numbers misheard against 2 (the interruptions included single words the caller never said, "Good." three times, which Whisper writes for what the suppressor leaves); babble 10 dB under, none completed against 5, because it removed the caller's own words along with the talkers'. With a television 5 dB under it changed nothing (identical counts), as it cannot tell a television from the caller.
- **What was not tried**: a suppressor for the voice detector only, the other suppressors the research names (RNNoise, DeepFilterNet), 8 kHz telephone audio, recorded noise.

**Offline check of the suppressor itself** (`tests/test_denoise.py`, needs its files in `models/`): it takes at least 10 dB off steady white noise, passes a voice at 384 samples (24 ms) late, is deterministic, and starts over on `reset()`. Loaded in a process that already holds onnxruntime, one denoiser's two networks added 12.8 MiB of resident memory, and 17.5 MiB after 500 frames. Its CPU cost is not measured yet (shared machine).

```sh
uv run --extra speech voice-desk models fetch
uv run --extra speech voice-desk measure --engines local --only order-status,order-asked-for-number,mid-sentence-pause,booking,interrupt-wrong-number,interrupt-early,interrupt-late,backchannel-then-interrupt,cough-during-answer --noise babble --snr 10 --denoise off --out results/noise
uv run --extra speech voice-desk measure --engines local --only order-status,order-asked-for-number,mid-sentence-pause,booking,interrupt-wrong-number,interrupt-early,interrupt-late,backchannel-then-interrupt,cough-during-answer --noise babble --snr 10 --denoise dtln --out results/noise
```

## Run 1: stand-in engines, 2026-11-20

| | |
|---|---|
| Machine | Laptop, 13th Gen Intel Core i5-13450HX (16 logical CPUs), Windows 11 (10.0.26300) |
| Software | Python 3.14.10, numpy 2.5.5, voice-desk at commit `c48b954` (see the note on later commits below) |
| Engines | **Stand-ins**: loudness detection with a tracked noise floor, a scripted recogniser (reveals the words of the audio heard so far; can mishear digits on purpose), and a tone voice (a voice-like buzz, not speech) |
| Agent | The rule-based stand-in, set to take **400 ms to its first text**, in place of a model's time to first token |
| End of turn | The design's silence-plus-text rule: 550 ms of silence when the words read as finished, 1,400 ms when they trail off |
| Network | None: the simulated phone and the server share a process |
| Test calls | The 20 in `calls.yaml`, run in real time: 51 timed answers and 8 interruptions |
| Reproduce | `uv run voice-desk measure` (writes `results/calls-standin-silence-text-400ms.json`; this run's file was not kept) |

**What these numbers are.** They measure the pipeline: turn detection, the agent loop, sentence streaming, playback, barge-in, read-back and memory. The speech models and the language model are replaced by stand-ins whose costs are known: a fixed 400 ms for the model and next to nothing for recognition and synthesis. With Silero, faster-whisper, Piper and a real model the stage times change (see "Not measured yet"). The pipeline's own share, and the behaviour around interruptions, echo, noise and misheard numbers, is what this run shows.

### Time to first audio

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

### Interruption to silence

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

### Behaviour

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

### What the test calls found, and what changed

The first runs of these calls found five problems, now fixed:

1. **Background noise was taken for speech for a whole call.** The loudness detector learned its noise floor only from frames it already judged quiet, so noise present from the first frame never counted as quiet. It now tracks the floor as a low percentile of the last five seconds.
2. **In noise, an interruption took 1.6 s to silence the agent.** The barge-in count reset on any single quiet frame, and the quiet ends of short words fall below the threshold in noise. Gaps under 160 ms between words no longer reset it: 1,577 ms became 288 ms.
3. **The agent paused on its own voice.** With the agent's echo at −22 dB in the microphone (weak echo cancellation), it paused about 50 times in each echo call, resuming every time. Even at −30 dB it did the same. A double-talk check now compares the microphone with the level being played: 61 and 45 pauses became 0, and an interruption over echo is still caught in 255 ms.
4. **Two harness errors.** The simulated caller waited for whole answers before an "interrupt" step, so early runs never interrupted. Background noise was set against a nominal level instead of the caller's speech RMS. Both were fixed before these numbers.
5. **The stand-in agent sent "I'm calling about a delivery" to the help articles.** This was fixed after this run (it changes the words of one call, not its timing).
6. **The booking call was counted complete when it was not.** It ended on an unanswered read-back of the name and date, because the simulated caller only answered read-backs of numbers, and calls without an order number had no real completion check. After this run the caller answers every read-back, and a call can name the words the agent must say to count as complete. Rerun on its own, the booking call then completed, with the booking time spoken, at 999 ms and 952 ms to first audio.

**A note on later commits.** The fixes in items 5 and 6 came after this run. They change the simulated caller and the stand-in agent, not the timing path. A full rerun of the 20 calls at the final commit was started, but the system stopped it because the machine ran low on memory, so the numbers above are from `c48b954`. To reproduce them at the final commit, run `uv run voice-desk measure`.

## Run 2: real speech engines, 2026-11-25

| | |
|---|---|
| Machine | The same laptop: 13th Gen Intel Core i5-13450HX (16 logical CPUs), Windows 11 (10.0.26300), CPU only |
| Software | Python 3.14.10, onnxruntime 1.32.0, faster-whisper 1.2.1, piper-tts 1.8.0, numpy 2.5.5, fastapi 0.165.0. The result file does not record a commit; the run started 11 seconds after commit `772a098` was made |
| Engines | **Silero VAD** (onnxruntime), **faster-whisper `base.en`** on the CPU with int8, and the Piper voice **`en_US-lessac-medium`** as the agent's voice |
| The caller | A second Piper voice, `en_GB-alan-medium`, trimmed so that the end of its audio is the end of speech; background noise is set against this voice's speech level |
| Agent | The rule-based stand-in, set to take **400 ms to its first text** |
| End of turn | The silence-plus-text rule: 550 ms of silence when the words read as finished, 1,400 ms when they trail off |
| Network | None: the simulated phone and the server share a process |
| Test calls | The 20 in `calls.yaml`, run in real time: 49 timed answers and 8 interruptions |
| Result file | [`results/calls-local-silence-text-400ms.json`](results/calls-local-silence-text-400ms.json) |

**What these numbers are.** The speech engines are real, the speech is synthetic: the caller is a Piper voice, not a person on a microphone, and it is the same voice in every call. The model is still the stand-in.

### Time to first audio

| | Median | p95 | Max |
|---|---:|---:|---:|
| **End of speech to first audio heard** (49 answers) | **1,279 ms** | **1,723 ms** | 1,795 ms |

37 of the 49 answers started inside the design's 1.5 s budget; 12 did not.

Where the time goes (server-side stage times; 50 answers, one more than above, because the server also answered the "Aha!" described below):

| Stage | Median | p95 |
|---|---:|---:|
| Waiting for the end of the turn | 585 ms | 826 ms |
| Final transcript (faster-whisper `base.en`) | 112 ms | 635 ms |
| First text from the agent (the stand-in's set 400 ms) | 401 ms | 401 ms |
| Speech for the first sentence (Piper) | 49 ms | 89 ms |
| End of speech to first audio *sent* | 1,293 ms | 1,728 ms |

- **About 290 ms more than the stand-ins at the median.** Most of it is Whisper. Whisper is not a streaming model, so the transcript is the audio transcribed again; the transcription started the moment the caller stopped is reused as the final one. It had finished in 18 of the 50 turns (the transcript then took under 4 ms), was waited for in 19 (35 to 413 ms), and in the other 13 the turn was transcribed again after the silence wait.
- **The longer end-of-turn waits are the same cost in another column.** All 15 turns whose wait passed 620 ms then took under 4 ms for the transcript: the rule was waiting for Whisper's text, because the partial text it had at 550 ms read as unfinished (or there was none). Short replies such as "Yes, that's right." are most of them.
- **Piper adds about 45 ms** before the first audio of a sentence, against about 5 ms for the tone.
- **The slowest answers** (the 12 over 1.55 s, up to 1.8 s) all spent 520 to 705 ms on the final transcript, waiting for it or redoing it. A faster transcript, not a shorter silence, is where this run's time is.

### Interruption to silence

| | Interruptions | Median | p95 | Max |
|---|---:|---:|---:|---:|
| All | 8 | **193 ms** | 289 ms | 289 ms |
| In quiet | 5 | 192 ms | | 289 ms |
| With background noise (15 and 20 dB below the caller) | 2 | 206 ms and 254 ms | | |
| With the agent's echo in the microphone | 1 | 189 ms | | |

Every interruption met the design's 300 ms target, and none was missed. The floor is the same rule as in Run 1: about 200 ms of speech before playback pauses.

### Behaviour

| Number | Result |
|---|---|
| Calls completed | **19 of 20**: the booking call was not (see below) |
| Missed barge-ins | **0** |
| False stops (an answer dropped for something that was not an interruption) | **1**, in `backchannel-then-interrupt` (see below) |
| False pauses (playback paused for something that was not an interruption) | **1**: the same "uh-huh" |
| Pauses that were not interruptions, then resumed | 0 |
| False cut-offs (the turn ended while the caller was still speaking) | **0**, including the 900 ms pause mid-sentence, which Whisper wrote as "My order number is... I'm 5180 and it's late." |
| Numbers misheard by the recogniser | 0: Whisper wrote every order number right. The two "misheard" calls mishear on purpose only with the scripted recogniser, so in this run they had nothing to correct |
| **Wrong numbers acted on** | **0**. The read-back still caught the caller's own slip in `interrupt-wrong-number` ("4471", then "No, it's 4472"), and only 4472 was looked up |
| Hand-offs | 2 of 2 expected |

### What went wrong, plainly

1. **The booking call did not complete.** The caller said "I have a booking under Priya Shah on March 12, what time is it?". Whisper `base.en` wrote "I have a booking and a pre-asshot on March 12, what time is it?". With no name in the sentence, the rule-based agent could not form a booking lookup, so it said "Sorry, I'm not sure I followed. Could you tell me a little more about what you need?". The scripted caller has nothing more to say in that call, so it ended there. Nothing wrong was looked up, and no wrong booking time was given: the agent asked instead of guessing. Names are where a small Whisper model is weakest, which is why a name and a date are read back before a booking is looked up; here there was no name to read back.
2. **One "uh-huh" stopped an answer: the false stop and the false pause are the same event.** In `backchannel-then-interrupt`, the caller said "uh-huh" 600 ms into "Let me check that order. Order five one eight zero is delayed at the depot...". Playback paused, as it does for any 200 ms of speech; that pause is the false pause. Whisper then wrote the sound as "aha", which was not on the list of backchannels, so it was taken for words: the answer stopped after "Let me check th" (the false stop), and "Aha!" became a caller turn, to which the agent said it had not followed. The caller never heard the order's status. The call still counts as completed, because the harness's test is that the right order was looked up and its number spoken, and the number had been spoken in the read-back. By "the caller heard the status" this call would not count, which would make 18 of 20. **Fixed since** (`76cde73`): "aha" and its spellings now resume the answer like "uh-huh". Not yet re-measured in the test calls; the offline check below shows which spellings the list now takes, and which it cannot.
3. **In the same call, a question about delivery times got the returns article.** "Thanks and how long do deliveries take?" matched the returns article on "and" and "long". The caller cut in before hearing it. **Fixed since** (`be121a8`): the article search ignores filler words and matches "deliveries" to "delivery". Not yet re-measured.

The calls themselves, turn by turn, are in the console's call log when `data/calls.db` from that run is present.

## Offline checks of the recogniser, 2026-11-27

These are not timings, so they were run on the shared server: what Whisper writes for a few short sounds and for spelled-out names, and what the agent does with that.

| | |
|---|---|
| Machine | AMD EPYC 9J14 96-Core Processor (8 logical CPUs), Linux 7.0.0-1013-oracle, CPU only |
| Software | Python 3.14.10, faster-whisper 1.2.1 (`base.en`, int8, beam 1), piper-tts 1.8.0, onnxruntime 1.32.0, numpy 2.5.5 |
| The speaker | The two Piper voices of the test calls, `en_GB-alan-medium` and `en_US-lessac-medium` |
| Reproduce | `uv run --extra speech voice-desk hear "uh-huh" "mhm" "no, wait"` (prints each transcript and whether it counts as a backchannel) |

A Piper voice varies its delivery a little, and the variation depends on what that voice said before, so the same word can come back in different forms. Each sound below was transcribed in three runs, each with the words in a different order. The table gives every form Whisper wrote.

**Backchannels and stop words.** While the agent speaks, a transcript that is only a backchannel resumes the answer, and anything else stops it. "Before" is the word list of `76cde73`; "now" is the list after this check.

| Said | What Whisper wrote (both voices, three runs) | Taken as a backchannel, before | Now |
|---|---|---|---|
| "uh-huh" | "Aha!", "Aha.", "Uh-huh!", "Uh-huh." | 4 of 4 | 4 of 4 |
| "aha" | "aha", "Oh, oh.", "Oh, ha." | 2 of 3 | 2 of 3 |
| "yeah", "right", "okay" | "Yeah.", "Yeah?", "Right.", "Right", "Okay." | 5 of 5 | 5 of 5 |
| "mhm" | "MHM", "M.H.M.", "M.H.N." | 1 of 3 | 2 of 3 |
| "mm-hm" | "MMHM", "and M.H.M.", "and MIMI CHM.", "MMA champ.", "MMA champ" | 0 of 5 | 1 of 5 |
| "mm-hmm" | "Amen.", "Amen on.", "Mm-Him.", "and Memhem." | 0 of 4 | 0 of 4 |
| **All backchannels** | 24 forms | **12** | **14** |
| "no", "wait", "no, wait", "hang on" | "No", "No.", "Now", "Wait.", "No way.", "No, wait.", "No wait.", "Hang on.", "Come on.", "I'm on." | 0 of 10 (right: each stops the answer) | 0 of 10 |

- **The clear words are safe.** "uh-huh", "yeah", "right" and "okay" were taken as backchannels in every form, and no form of "no", "wait" or "hang on" was. The test `test_backchannel.py` holds both, through the real voice and recogniser.
- **A murmur is not a word, and a word list cannot hold it.** "mhm", "mm-hm" and "mm-hmm" came back as letters, as other words ("Amen", "MMA champ") or with an "and" in front. 10 of the 24 forms would still stop the answer. These are synthetic voices saying a written "mm-hmm"; a person's hum may come out differently, which this check does not show.

**Spelled-out names.** Whether a "spell it" path for names would be reliable on this recogniser: one run, each voice saying six spellings.

| Said | `en_GB-alan-medium` | `en_US-lessac-medium` |
|---|---|---|
| "P, R, I, Y, A." | "P-R-I-Y-A." (right) | "P-R-I-Y-A." (right) |
| "S, H, A, H." | "SHAH" (right) | "S-H-A-H." (right) |
| "O, K, A, F, O, R." | "Okay, AFOR" | "Okay, a F or" |
| "Shah, S H A H." | "HRSHH" | "HR, SHH." |
| "Papa, Romeo, India, Yankee, Alfa." | "Nepal, Romeo, India, Yankee, Alpha." | "Papa Romeo India, Yankee Alpha." (right) |
| "T, O, M." | "T-O-M." (right) | "T.O.M." (right) |

7 of 12 came back as the letters spelled. "O, K" became "Okay" for both voices, so any name with those letters fails the same way. That is not reliable enough to build on, so names are listed as not solved in the README.

## Not measured yet

- **Whether a real model answers policy only from the articles, and hands off when it should, over many calls.** Run 3 has Claude Haiku 5.5 and Opus 5.5 on the twenty test calls, which check completion, read-backs, interruptions and hand-off on request; it does not score what the model says against the articles.
- **The other providers' models** (Gemini, OpenAI, OpenRouter): they need their keys.
- **Real recorded audio**, including the browser's own echo cancellation, a real microphone, real noise, accents and more than one voice. The test calls are synthetic; their timings come from the caller's side of the simulation, and Smart Turn is measured on synthetic speech it was not trained on.
- **Network time and a real phone line.** The simulated phone shares the server's process.
- **Claims blocked with a real model.** How often Claude Haiku 5.5 (or any model) says an action is done when no tool ran, on calls that book and cancel. The twenty test calls have no write in them, and the rule-based stand-in claims nothing on them; its one deliberate slip ("move my booking") is in `test_claims.py`, not in the twenty.
- **What the claim check costs in time.** A sentence that claims nothing is passed on at the same cut the speech stage made before, so none is expected; one that claims an action waits for that reply's tools. Not measured yet (shared machine).

### The commands (Run 3 used these)

Run these one at a time with nothing else heavy running, since every number is a wall-clock time. Each writes a JSON file and stores its calls in `data/calls.db`. `--out` keeps them apart from the laptop's file.

```sh
uv sync --extra speech && uv run voice-desk models fetch
uv run voice-desk measure --out results/server                                          # stand-ins, at the final commit
uv run --extra speech voice-desk measure --engines local --out results/server                       # real engines, silence + text
uv run --extra speech voice-desk measure --engines local --turn smart-turn --out results/server     # real engines, Smart Turn v3
uv run --extra speech voice-desk measure --engines local --turn silence --out results/server        # real engines, silence alone
```

Each run takes about ten minutes. The `machine` block in each file now names the processor on Linux too (it read only "x86_64" there before `7afb7e6`).

**With a real model.** These need `ANTHROPIC_API_KEY` and cost money, so they go through a budget gate. Each sends about three requests per call (twenty calls) with a prompt of about 1,500 tokens. With `--llm`, `measure` stops at once if the key is missing rather than measure the stand-in, and its summary adds the model's own time to its first words (`llm_first_text_ms`, from the server's clock) beside the time to first audio at the caller:

```sh
ANTHROPIC_API_KEY=... uv run voice-desk measure --llm anthropic:claude-haiku-5-5 --out results/server                       # Haiku 5.5, effort low, stand-in speech
ANTHROPIC_API_KEY=... uv run voice-desk measure --llm anthropic:claude-opus-5-5 --out results/server                        # Opus 5.5, effort low
ANTHROPIC_API_KEY=... uv run voice-desk measure --llm anthropic:claude-opus-5-5 --effort none --out results/server          # Opus 5.5 at its own default (medium)
ANTHROPIC_API_KEY=... uv run --extra speech voice-desk measure --engines local --llm anthropic:claude-haiku-5-5 --out results/server   # Haiku 5.5 with the real speech engines
```

`VOICE_DESK_LLM=anthropic:claude-haiku-5-5` (and `VOICE_DESK_EFFORT`) work in place of the flags. The files are named after the model and effort, for example `calls-standin-silence-text-anthropic-claude-haiku-5-5-effort-low.json`. The stand-in speech engines take next to no time, so the first two runs isolate the model; the last is the whole call as a caller would hear it.
