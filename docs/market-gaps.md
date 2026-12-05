# Market gaps voice-desk closes, and what is still open (2026-12-01)

What builders and businesses report that AI voice-agent platforms do not serve well, from the research of
2026-12-01, and what voice-desk now does about each. Every source is linked; the tags say who is speaking:
**[Builder]** a developer on GitHub, HN or DEV; **[Vendor]** a vendor's own docs.

## 1. An agent says an action happened when no tool ran, and a callback books twice

**The evidence**

- **[Builder]** A builder of Retell + n8n phone agents for home-service companies: "The worst failure on a phone line
  is a caller who thinks they have an appointment and does not." His agent told callers they were booked when nothing
  was written, and a caller who rang back an hour later got a second booking. His fix was a code gate: the agent may
  say "booked" only when the tool returns success. [DEV: Goracke, 2026-11](https://dev.to/haydengoracke/what-broke-when-i-put-an-ai-voice-agent-on-real-phone-lines-f4b)
- **[Builder]** LiveKit #7551 (2026-09-29), on OpenAI's GPT-Live model: "Sometimes it doesn't delegate a turn that the
  prompt says must be delegated. The backend's tools then never run, while the caller is often told the action is
  happening." The author asked for a code-level fallback. [livekit/agents #7551](https://github.com/livekit/agents/issues/7551)
- **[Vendor-summary]** A Google Calendar guide for AI receptionists lists a booking that "never lands in your calendar
  at all" among the failure modes. [OnCallClerk](https://oncallclerk.com/blog/google-calendar-ai-receptionist-setup)
- No platform found documents a code-level "no claim without a tool result" check; Vapi, Retell and Bland rely on the
  prompt and the builder's tool design (an inference from their docs and the issues above).

**What voice-desk does** ([README](../README.md#bookings-and-no-action-claimed-without-a-tool-result))

- Every sentence the model writes is checked before it is spoken ([`claims.py`](../src/voice_desk/claims.py)). One
  that says something was booked, cancelled, changed, sent, refunded or transferred is spoken only if a tool result in
  this turn backs it; otherwise the caller hears what is true, built in code, and the call log counts a claim blocked.
- A write (a booking or a cancellation) is read back and runs only after the caller's yes; the slot is held for that
  call in between and checked again before the write.
- Every write carries an idempotency key made from what it does, so a retry after a lost reply, a second yes or a
  callback finds it done.
- Tests: [`tests/test_claims.py`](../tests/test_claims.py), with scripted models that claim actions no tool ran.

**Still open**

- The check is a list of English patterns: a claim worded in a way it does not know is spoken.
- The diary is made up. A real calendar (Google Calendar, Cal.com, CalDAV), confirmation by SMS or email, and
  matching a callback by caller ID need a phone line and accounts this project does not have.

## 2. Names and numbers in call logs, kept with no limit

**The evidence**

- **[Vendor]** Retell launched PII redaction in August 2025; its own HIPAA guide says its "Everything except PII" mode
  excludes PII "when possible", and advises spot-checking.
  [Retell](https://www.retellai.com/blog/introducing-retell-ai-pii-redaction-data-security-made-easy);
  [Retell guide](https://www.retellai.com/learn/hipaa-compliance-for-ai-phone-agents-what-healthcare-teams-need-to-know)
- **[Builder]** A Vapi user building their own: "building a PHI redaction middleware for Vapi — feedback wanted".
  [Vapi support](https://support.vapi.ai/t/33359953/building-a-phi-redaction-middleware-for-vapi-feedback-wanted)
- **[Builder]** In Dograh, the most-starred self-hosted Vapi alternative: "Langfuse traces should be private or behind
  an environment variable". [dograh #658](https://github.com/dograh-hq/dograh/issues/658)
- **[Vendor]** ElevenLabs has conversation-history redaction; LiveKit publishes a recording-consent recipe; vendor
  guides count 9 to 12 US states that need every party's consent.
  [ElevenLabs](https://elevenlabs.io/docs/eleven-agents/customization/privacy/conversation-history-redaction);
  [LiveKit](https://docs.livekit.io/recipes/recording-consent/);
  [Thoughtly](https://thoughtly.com/blog/call-recording-consent-ai-voice-agents-state-guide)

**What voice-desk does** ([README](../README.md#privacy-what-the-call-log-keeps-and-for-how-long))

- The stored call log masks names, phone numbers, emails, card-like numbers, ID numbers and references, by default on
  the console and always in public mode ([`privacy.py`](../src/voice_desk/privacy.py)). The call itself, the live
  view and the hand-off record a person acts on keep the real values. Names are masked by what the call learned (tool
  arguments, "my name is ..."), and the whole call is masked again when it ends.
- `VOICE_DESK_RETENTION_DAYS` deletes old calls; `0` keeps nothing once a call ends.
- `VOICE_DESK_CONSENT` adds a line to the greeting saying what is kept, heard in full even if the caller cuts in.
- Tests: [`tests/test_privacy.py`](../tests/test_privacy.py), and public mode's in
  [`tests/test_public.py`](../tests/test_public.py).

**Still open**

- A name said with nothing marking it as a name, and street addresses, are not masked: masking is by pattern and by
  what the call knows, not by a model guessing at names.
- There is no audio recording to redact, so two-channel recording ([livekit #2310](https://github.com/livekit/agents/issues/2310))
  is not here either.

## 3. A voice front-end for the tools people already have, with a yes before anything risky

**The evidence**

- **[Builder]** VoiceMode (1.5k stars), the most popular open voice front-end for Claude Code: "The main pain point with
  voicemode is that it uses VAD and its not interruptible"; its maintainer: barge-in is "table stakes". Its later fix
  is a control channel driven by keys or keywords, not by voice. [voicemode #312](https://github.com/mbailey/voicemode/issues/312)
- **[News]** Claude Code's `/voice` is push-to-talk dictation with text replies; OpenAI's full-duplex GPT-Live voice is
  in Codex desktop, for OpenAI models only. [TechCrunch](https://techcrunch.com/2026/03/03/claude-code-rolls-out-a-voice-mode-capability/);
  [VentureBeat](https://venturebeat.com/ai/agentic-coding-goes-hands-free-as-openai-brings-gpt-lives-full-duplex-voice-control-to-codex-and-chatgpt-on-the-desktop/)
- **[Builder]** A phone route to Claude needs a Vapi account and number. [claude-code-voice-skill](https://github.com/abracadabra50/claude-code-voice-skill)
- None of the front-ends found (VoiceMode, Ski, Smalt, TalkiTo, Jauvex, dashvox) advertises reading back and confirming
  a risky action before it runs (from their READMEs and posts; their code was not audited).
- **[Vendor]** The MCP spec: "Hosts must obtain explicit user consent before invoking any tool", and annotations
  "should be considered untrusted, unless obtained from a trusted server". [MCP specification](https://modelcontextprotocol.io/specification/latest)

**What voice-desk does** ([README](../README.md#use-it-with-your-own-ai-tool))

- `--mcp-config` names a JSON file of MCP servers (the shape Claude Desktop and Claude Code use); voice-desk starts them
  over stdio, lists their tools and gives them to the agent ([`mcp.py`](../src/voice_desk/mcp.py)).
- A tool not marked `readOnlyHint` is read back and runs only after a clear yes; `confirm` asks for a yes even for a
  tool that says it only reads. The claim check covers these tools, a write runs once per call, a tool that takes an
  idempotency key gets one, and what a server returns is passed to the model as data.
- Barge-in, the hand-off record, the masked call log and the read-back work as for the desk's own tools.
- Self-hosted only: public mode never starts an MCP server.
- Tests: [`tests/test_mcp.py`](../tests/test_mcp.py) against [a small calendar MCP server](../tests/fake_mcp_server.py)
  over stdio.

**Still open**

- Servers over HTTP (Streamable HTTP with OAuth) are not supported, only stdio.
- It is a voice front-end for MCP tools, not for a coding agent's own loop: driving Claude Code or Codex by voice, with
  their progress spoken and a run cancelled by barge-in, is not built.
- No phone line: calls come from the browser.

## 4. Any model, a local one included, and a stack that runs offline

**The evidence**

- **[Builder]** In the Launch HN for Speko (2026-08): teams said swapping providers "always looked like an R&D project",
  and "DeepSeek-V4-Pro plus a small dedicated STT beat an end-to-end frontier voice model on cost-per-minute by ~10x".
  [HN 49332751](https://news.ycombinator.com/item?id=49332751)
- **[Builder]** "Ask HN: What's the current best local/open speech-to-speech setup?" (2026-01, 265 points): fully local,
  low latency, with barge-in; "I have 4 vCPU threadripper CPU only"; "For that use case, low latency beats smarts."
  [HN 46731068](https://news.ycombinator.com/item?id=46731068)
- **[Builder]** Self-hosters lose LiveKit's adaptive interruption and Krisp noise cancellation, which need LiveKit
  Cloud. [livekit/agents #6033](https://github.com/livekit/agents/issues/6033);
  [livekit/agents #5507](https://github.com/livekit/agents/issues/5507)
- **[Vendor]** Ollama, LM Studio, llama.cpp and vLLM all serve the OpenAI chat API.
  [Ollama](https://docs.ollama.com/api/openai-compatibility)

**What voice-desk does** ([README](../README.md#a-local-model-no-api-cost))

- `VOICE_DESK_LLM=local:<model>` uses a model server on the user's own machine, through agentllm's `local:` provider
  (`LOCAL_LLM_BASE_URL`, Ollama by default), with no key and no API cost; `compat:<model>` any OpenAI-compatible
  endpoint. The server is asked for its models at start, and if it is not there the console says where it looked.
- With the local speech engines (Silero VAD, faster-whisper, Piper), nothing leaves the machine.
- The rules in code (read-back, claim check, hand-off) hold whichever model answers.
- Tests: [`tests/test_local.py`](../tests/test_local.py), against [a fake local model server](../tests/fake_openai.py).

**Still open**

- **Time to first audio on a local model is not measured yet**, on any hardware; nor which local models call the
  desk's tools reliably.
- A local model on the hosted desk's two ARM CPUs would compete with Whisper, so the public desk does not offer one.
- LiveKit's adaptive interruption model has no local equivalent here either: barge-in is a double-talk check, a
  backchannel word list and a 200 ms rule. Noise suppression is section 6.

## 5. Tests that pass on hand-made input and fail at the caller's ear, and no gate to catch it

**The evidence**

- **[Builder]** "Tests passed, production failed": live tool arguments arrived nested differently from the hand-typed
  ones his tests used; he now replays captured bodies. [DEV: Goracke, 2026-11](https://dev.to/haydengoracke/what-broke-when-i-put-an-ai-voice-agent-on-real-phone-lines-f4b)
- **[Builder]** In the Cekura Launch HN thread: testing "against real APIs is a nightmare, you get flakiness"; text
  injection "is not enough"; and a wish for "closing the dev-test-debug loop so that Claude Code can develop on its own".
  [HN 47232903](https://news.ycombinator.com/item?id=47232903)
- **[Builder]** Pipecat users ask to test in text, skipping speech. [pipecat #1335](https://github.com/pipecat-ai/pipecat/issues/1335)
- **[Vendor]** Commercial testing (Cekura, Hamming, Coval) is a funded category; the open harnesses found (PanchoVoice,
  callbench, livekit_agent_simulator, EVA-Bench) are weeks old and advertise latency, barge-in stop time and WER, not
  false-stop or echo counts (from their READMEs; their code was not audited).
  [DeepEval's roundup](https://deepeval.com/blog/top-5-open-source-voice-ai-evaluation-tools)

**What voice-desk does** ([README](../README.md#a-regression-gate-for-ci))

- `voice-desk gate` runs the twenty test calls (or reads a run already made), checks the failure counts taken at the
  simulated caller's ear (false stops, echo false stops, false pauses, false cut-offs, missed barge-ins, wrong numbers
  acted on, claims blocked, calls completed) and the claim check over a fixed set of sentences
  ([`claims.EXAMPLES`](../src/voice_desk/claims.py)) against thresholds, writes JUnit XML and exits 1 on a regression
  ([`gate.py`](../src/voice_desk/gate.py)). Timing is checked only when asked for.
- CI runs it as its own job. Over the recorded runs it fails the four from before the echo fix of 2026-11-28 (18 to 32
  false stops each) and passes the four after ([RESULTS](../RESULTS.md#the-gate-over-the-recorded-runs)).
- Tests: [`tests/test_gate.py`](../tests/test_gate.py).

**Still open**

- It gates this desk's calls, not another team's agent over a WebSocket or a phone number.
- No replay of a recorded real call as a regression test, no accented or multi-voice callers.
- No MCP tool for a coding agent to run the suite and read the failures: it can run the command and read the JUnit file.

## 6. Noise: the desk tested only 15 to 20 dB below the caller, and no open noise suppression

**The evidence**

- **[Builder]** LiveKit's noise cancellation (Krisp) needs LiveKit Cloud and is billed from May 2026; for a self-hoster
  the only open option is a third-party DTLN plugin. [livekit/agents #5507](https://github.com/livekit/agents/issues/5507)
- **[Builder]** Pipecat users asked twice for open noise suppression, RNNoise and DeepFilterNet (both issues closed).
  [pipecat #2374](https://github.com/pipecat-ai/pipecat/issues/2374); [pipecat #3266](https://github.com/pipecat-ai/pipecat/issues/3266)
- **[Vendor]** Krisp's own post says noise cancellation improves turn-taking (2025-03; a vendor selling it).
  [HN 43467988](https://news.ycombinator.com/item?id=43467988)
- **[Builder]** "Not too much success with voice in noisy environments" (from the earlier notes).

**What voice-desk does** ([README](../README.md#noise-tested-at-harsher-levels-and-an-opt-in-suppressor))

- The test calls can now carry babble, TV or street noise as well as white, at any level under the caller
  (`voice-desk measure --engines local --noise babble --snr 5`), and `--denoise dtln` puts an open suppressor, DTLN
  (MIT, 4 MB, onnxruntime), in front of the voice detector and Whisper ([`denoise.py`](../src/voice_desk/engines/denoise.py),
  [`noise.py`](../src/voice_desk/noise.py)). It is off by default and not offered by the public desk.
- Both were measured on nine test calls on the real engines ([RESULTS](../RESULTS.md#noise-and-noise-suppression-2026-12-05)).
  Result: the desk holds at 5 to 10 dB of street or white noise (8 of 9 calls, as in a quiet room), and fails with people talking behind the caller (babble 10 dB under: 30 false stops, 5 of 9 completed; 5 dB: none; a television: none). DTLN, tried as the open suppressor, did not help anywhere and was worse in the two hardest settings (street 0 dB, babble 10 dB), so it is off and not recommended; no wrong number was acted on in any run.
- Tests: [`tests/test_noise.py`](../tests/test_noise.py), [`tests/test_denoise.py`](../tests/test_denoise.py).

**Still open**

- **The gap is not closed.** The desk is not robust to people talking behind the caller or a television, and the one
  open suppressor tried does not fix it. What would is a voice detector that knows whose voice is the caller's
  (target-speaker detection) or an interruption model like LiveKit's adaptive mode (the gap of section 4); neither is here.
- The noise is synthetic: babble and TV are made from this project's own Piper voices, street from numpy. No recorded
  babble, television or street, and no real microphone.
- One run per configuration, nine calls each: a difference of a call or two is not a finding, and the results say so.
- RNNoise and DeepFilterNet were not tried. A suppressor that helps the recogniser, or one used only for the voice
  detector, is not found here.
- Its CPU cost is not measured yet (shared machine); it holds about 18 MiB per call.
