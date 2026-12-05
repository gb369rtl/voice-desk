> **What this is.** The research behind the README's "The problem" section: what callers and builders run into with AI voice agents on phone and support calls, with every source, a ranking, and a verdict on voice-desk for each problem. Researched on 2026-11-27, and copied here unchanged. The verdicts in section 4 ("Does voice-desk solve each problem?") were written **before** the fixes listed in the README: since then the greeting says it is an AI, a policy answer needs a help article that answers the question, asking for a person works at any point and hands off with a full record, a keypad takes order numbers, and more backchannel spellings resume the answer. The README's table says what voice-desk does now, with the proof for each.

# Problems callers and builders hit with AI voice agents on phone and customer-service calls, and how voice-desk measures up against them

Scope: AI phone and customer-service voice agents (Vapi, Retell, Bland, LiveKit Agents, Pipecat, OpenAI Realtime, ElevenLabs, deployed company lines). Research date 2026-11-27. Evidence is 2025-2026 unless marked **[Background, pre-2025]**.

Each finding carries a tag for where it comes from:
- **[User report]**: a caller or consumer complaint.
- **[Builder report]**: a developer's GitHub issue or forum comment.
- **[Vendor claim]**: a vendor's own figure or statement.
- **[Vendor-run benchmark]**: a benchmark published by a vendor, often one that ranks itself.
- **[3rd-party benchmark]**: a benchmark by someone who does not sell the platforms being ranked.
- **[Academic]**: a paper.
- **[Survey: vendor-sponsored]** or **[Survey: analyst]**.
- **[News]** and **[Regulation]**.

Product facts come from the voice-desk files: [README.md](/home/ubuntu/Companies/Projects/voice-desk/README.md), [DESIGN.md](/home/ubuntu/Companies/Projects/voice-desk/DESIGN.md), [RESULTS.md](/home/ubuntu/Companies/Projects/voice-desk/RESULTS.md). A few points were checked in the source (`src/voice_desk/call.py`, `agent.py`, `desk.py`, `engines/asr.py`).

---

## 1. What do callers and builders complain about?

### Takeaway
Callers complain that the agent does not understand them: it mishears, makes them repeat, or loops. They also complain that it is hard to reach a human and that the context is lost when they do. Builders complain mostly about turn-taking: the agent cuts callers off on pauses, gets false barge-ins from echo, backchannels and noise, and framework interruption logic has bugs. Next come latency that is worse than vendors advertise, entity transcription (names, alphanumerics), telephony audio, cost, and how hard voice agents are to test.

### Cited Findings

**A. Turn-taking: cutting the caller off, and talking over them**
- **[Builder report]** In an HN "Show HN: I built a sub-500ms latency voice agent" thread (about March 2026; the page reads "8 months ago"):
  - Commenters said fixed silence thresholds cause interruptions. One said they "ended up intentionally um-ing to finish my thoughts before getting answer". Another worried "they will assume I'm done talking when I'm thinking".
  - One builder said Pipecat's smart-turn-v3 "only works well when you say a short sentence in a clear voice".
  - The author's main lesson was that turn-taking matters more than transcription, and that end-of-turn should be semantic, not VAD-only.
  - [HN 47224295](https://news.ycombinator.com/item?id=47224295)
- **[Builder report]** In other HN threads, builders said that tuning an agent to answer faster makes it talk over users ("if you tune it to be too short, the AI agent will talk over you"). The core failure in a turn-detection thread was "Any time there's a short pause in a user's speech, it ends up interrupting them". [HN 42497868](https://news.ycombinator.com/item?id=42497868) **[Background, Dec 2024]**; [HN 41710227](https://news.ycombinator.com/item?id=41710227) **[Background]**
- **[Builder report]** Pipecat Smart Turn issues:
  - The model ends the turn too early on short Hindi utterances ("theek hai", "haan"). A maintainer replied that the model cannot tell an answer from a backchannel because it gets no input about whether the agent is speaking. [pipecat-ai/smart-turn #18](https://github.com/pipecat-ai/smart-turn/issues/18)
  - On phone audio, short replies like "Sure" hang about 5 s because the stop strategy never fires and the timeout fallback takes over. [pipecat #3643](https://github.com/pipecat-ai/pipecat/issues/3643)
  - The HTTP Smart Turn analyzer bug makes every turn wait the full 3 s `stop_secs`. [pipecat #6364](https://github.com/pipecat-ai/pipecat/issues/6364)
  - One user turn produces several LLM generations and spoken replies. [pipecat #4912](https://github.com/pipecat-ai/pipecat/issues/4912)
  - A user turn is silently skipped when STT arrives after VAD. [pipecat #4279](https://github.com/pipecat-ai/pipecat/issues/4279)
  - I did not check the dates and fix status of these issues.

**B. False interruptions: echo, backchannels, and noise stopping the agent**
- **[Builder report]** "AgentSession using Deepgram STT continuously interrupts itself": the agent "will say the first few words but then cut itself off". The log shows "speech interrupted by audio activity". The issue was opened 2026-01-30. A maintainer confirmed it as a bug, and it was closed 2026-03-06. [livekit/agents-js #1009](https://github.com/livekit/agents-js/issues/1009)
- **[Builder report]** LiveKit Python issues:
  - Phantom repeated `agent_false_interruption` events "severely delay speech playback". [livekit/agents #4615](https://github.com/livekit/agents/issues/4615)
  - Resuming after a false interruption is "completely broken" after upgrading from 1.2.18 to 1.3.3. [#4039](https://github.com/livekit/agents/issues/4039)
  - An agent response is silently dropped from conversation history when `resume_false_interruption=True`, so the author disabled it. [#5038](https://github.com/livekit/agents/issues/5038)
  - `allow_interruptions=False` is ignored. [#3627](https://github.com/livekit/agents/issues/3627), [#4316](https://github.com/livekit/agents/issues/4316)
  - A user interruption is out of sync, or dropped, when blocking logic runs during TTS. [#4183](https://github.com/livekit/agents/issues/4183)
  - I did not check the dates of these issues beyond what the search showed.
- **[Builder report]** In the same HN thread, one builder asked how an open mic avoids the agent interrupting itself. The author said Twilio "appeared to handle echo" but did not know where in the stack. [HN 47224295](https://news.ycombinator.com/item?id=47224295)
- **[Vendor claim]** LiveKit's docs say "adaptive" interruption mode "uses an audio model to distinguish real interruptions from backchannel acknowledgments", and the agent resumes after a false interruption. [LiveKit turns docs](https://docs.livekit.io/agents/logic/turns/)
- A third-party guide says adaptive mode has been the default since March 2026 (Agents 1.5.0+). It credits LiveKit with the claim that about half of VAD-triggered barge-ins are rejected as false, mostly "uh-huh". I could not find LiveKit's own publication of that figure. [Forasoft guide](https://www.forasoft.com/blog/article/livekit-ai-agents-guide)
- **[Builder tutorial, low quality]** DEV Community tutorials say Retell's default VAD sensitivity (0.5) triggers false interruptions, and recommend 0.75-0.85 for production. Unverified against the vendor docs. [DEV: callstacktech](https://dev.to/callstacktech/rapid-deployment-with-no-code-builders-a-guide-to-retell-ai-131a)

**C. Barge-in race conditions and state after an interruption**
- **[Builder report]** A builder running production Twilio, Deepgram and ElevenLabs agents wrote: "We had a bug where a barged-in appointment confirmation was still triggering the downstream booking pipeline." [HN 47224295](https://news.ycombinator.com/item?id=47224295)
- **[Builder report]** Interrupted speech is dropped from history when audio is paused before `first_frame_fut` resolves, so the history no longer matches what the caller heard. [livekit/agents #5038](https://github.com/livekit/agents/issues/5038)

**D. Mishearing and misunderstanding the caller (numbers, names, accents, noise)**
- **[User report, survey via secondary source]** The Five9 2026 Consumer CX Report is said to find that "46% say the top reason they abandon AI is that it repeatedly misunderstood them". This comes through CMSWire coverage. I could not find it in the Five9 press release itself. [CMSWire](https://www.cmswire.com/contact-center/contact-center-leaders-you-have-10-minutes/)
- **[News]** Taco Bell's drive-thru voice AI (more than 500 locations, more than 2 million orders) drew viral complaints, including a prank order for 18,000 cups of water and reports of misheard orders and unwanted extras. Taco Bell's digital chief told the WSJ "We're learning a lot", and the company slowed the rollout; staff monitor orders and step in. The coverage is from August 2025. [PYMNTS](https://www.pymnts.com/artificial-intelligence-2/2025/taco-bell-reconsiders-voice-ai-after-seeing-mixed-results/); [eWeek](https://www.eweek.com/news/taco-bell-ai-drive-thru-setbacks/)
- McDonald's removed its IBM drive-thru AI in 2024 after mix-ups. **[Background]** [eWeek](https://www.eweek.com/news/taco-bell-ai-drive-thru-setbacks/)
- **[Builder report]** One builder said they have had "not too much success with voice in noisy environments". [HN 47224295](https://news.ycombinator.com/item?id=47224295)
- **[User report, vendor anecdote]** A stroke survivor was "upset and frustrated" when an AI receptionist could not understand her speech. This is reported second-hand on a vendor site and is unverified. [Zento](https://zento.tech/news/ai-voice-agents-fail-when-they-can-t-understand-real-customers)

**E. Reaching a human, and having to repeat everything after a hand-off**
- **[Survey: analyst]** Gartner (press release 2026-08-04; 3,566 B2B and B2C customers, fielded February-March 2026) found that 87% say companies using GenAI for service must provide access to a human agent. The most common thing that would win over reluctant customers is the ability to switch to a human. [Gartner](https://www.gartner.com/en/newsroom/press-releases/2026-08-04-gartner-survey-finds-87-percent-of-customers-say-companies-using-genai-for-customer-service-must-provide-access-to-a-human-agent0)
- **[Survey: vendor-sponsored]** Five9 (2026-06-24; Hanover Research; 3,000 consumers in the US, UK and Germany, April 2026) found:
  - Two-thirds still prefer a human.
  - "83% of consumers say they still have to repeat themselves at least sometimes after being transferred", even though nearly all businesses say they preserve context.
  - 71% say it is very or extremely important to know when they are talking to an AI.
  - Phone is the most preferred service channel overall, rising with age from 23% of Gen Z to 66% of the Silent Generation.
  - [Five9 2026](https://www.five9.com/news/news-releases/new-five9-research-ai-adoption-cx-hits-92-consumer-trust-still-depends-human)
- **[Survey: vendor-sponsored]** Five9 (2025-03-13; Zogby; 1,006 consumers in the US, UK and Canada) found:
  - 86% value human interaction more than a fast response.
  - 59% prefer an instant AI chatbot to waiting for a live agent.
  - The top frustrations are long holds, being forced into channels they do not want, and inconsistent hand-offs.
  - [Business Wire / Five9](https://www.businesswire.com/news/home/20250313095147/en/New-Five9-Research-Reveals-Balancing-AI-with-Human-Connection-is-Key-to-Winning-Customer-Experience)
  - 72% are open to AI if they can reach a human. [CallCentreHelper](https://www.callcentrehelper.com/five9-research-consumers-open-ai-254181.htm)
- **[Survey via secondary sources]**:
  - Gradient Labs (3,000 consumers): four in five have deliberately tried to get around an AI agent to reach a human, although 87% of AI users had their issue fully or partly resolved.
  - SurveyMonkey 2025: 79% of Americans would rather talk to a human.
  - Kinsta 2025: 93% want a human.
  - Twilio 2025: 78% say switching from AI to a human is important.
  - All of these are via [Master of Code](https://masterofcode.com/blog/ai-in-customer-service-statistics) and [SurveyMonkey](https://www.surveymonkey.com/curiosity/customer-service-statistics/). The original reports were not checked.
- **[Survey: analyst, from search snippet]** Gartner (2026-09-02) found that only 27% of customers would try a company chatbot again after a bad experience. The page returned 403, so this is unverified beyond the snippet. [Gartner](https://www.gartner.com/en/newsroom/press-releases/2026-09-02-gartner-finds-only-27-percent-of-customers-would-try-a-chatbot-again-after-a-negative-experience)

**F. Latency and dead air**
- **[Builder report]** HN commenters:
  - One called voice assistant latency "annoyingly slow", saying it makes people doubt whether the request worked.
  - One compared a 0.4-0.5 s delay to a satellite phone.
  - One said Alexa+ "takes way too long to respond".
  - A former Alexa engineer said almost no Alexa response was under 500 ms.
  - One builder found the Twilio edge hop added 150-250 ms for callers in India reaching US-East.
  - [HN 47224295](https://news.ycombinator.com/item?id=47224295)
- **[Vendor claim]** Telnyx says that "at about two seconds of silence, callers think the line dropped". [Telnyx](https://telnyx.com/resources/voice-ai-agents-compared-latency)

**G. Hallucinated policies and confident wrong answers**
- **[Vendor anecdote, unverified]** A bank's voice agent is said to have invented a fee-waiver policy on day four of a rollout ("any time you ask, just like our policy says"). The bank is not named. [Velsof roundup](https://www.velsof.com/ai-automation/voice-ai-agents-production-failures/); [Suprmind](https://suprmind.ai/hub/insights/voice-ai-hallucinations/)
- **[Background, 2024]** Air Canada was held responsible for its chatbot's invented refund policy. This was chat, not voice. [Suprmind summary](https://suprmind.ai/hub/insights/voice-ai-hallucinations/)
- I found no well-documented, named 2025-2026 incident of a *voice* agent stating a false policy (see Gaps).

**H. Cost per minute**
- **[Vendor-competitor content]** Vapi's $0.05/min platform fee excludes STT, LLM, TTS and telephony. All-in estimates across blogs run from $0.08-0.13 (said to be Vapi's own calculator) to $0.23-0.33/min for production. Retell is about $0.13-0.14 all-in and Bland about $0.12-0.14. US telephony is about $0.014-0.015/min, plus concurrency and phone-number fees. Most of these pages are written by competitors or resellers. [Bland pricing comparison 2026](https://www.bland.ai/blog/voice-ai-platform-pricing-comparison-2026); [11x Vapi guide](https://www.11x.ai/guides/vapi-pricing); [pxlpeak](https://pxlpeak.com/blog/ai-tools/vapi-pricing-breakdown)
- **[Builder report]** One builder found Cerebras too expensive for a client ("the $50/month or pay as you go was just not reliable") and Groq latency inconsistent. A question about cost in the thread went unanswered. [HN 47224295](https://news.ycombinator.com/item?id=47224295)

**I. Testing before launch, and seeing what happened**
- **[Builder report]** A builder argued that regulated industries need visibility into what the agent heard and is about to say before it acts. That favours cascaded pipelines over end-to-end speech models. [HN 47224295](https://news.ycombinator.com/item?id=47224295)
- **[Vendor claim]** At least 11 commercial voice-agent testing platforms existed in 2026 (Hamming, Cekura, Coval, Bluejay and others). They sell simulated calls across accents, noise and interruptions, regression runs on every prompt or model change, and replay of production calls. The size of the market suggests demand, but the claims are vendor marketing. [Speechmatics list](https://www.speechmatics.com/company/articles-and-news/de-risk-your-voice-agent-11-best-voice-agent-testing-platforms); [Hamming guide](https://hamming.ai/resources/voice-agent-testing-guide); [Cekura](https://www.cekura.ai/blogs/best-practices-for-ai-voice-agent-testing)

**J. Telephony audio**
- **[Builder report]** Smart Turn v3 "silently breaks" at `audio_in_sample_rate=8000` on Twilio telephony paths: the model expects 16 kHz, and Twilio's guide recommends 8 kHz. [pipecat #3844](https://github.com/pipecat-ai/pipecat/issues/3844)
- **[Vendor claim]** Deepgram's March 2026 blog estimates that 8 kHz telephony adds 8-12% absolute WER compared with wideband audio. I found no primary study behind the figure. [Deepgram](https://deepgram.com/blog/noise-robust-speech-recognition-techniques)

**K. Disclosure and the right to a human (regulation)**
- **[Regulation]** California AB 1609, the "Right to Human Customer Service Act" (Cal. Stat. 2026 ch. 733), takes effect 2027-01-01. Its terms:
  - It covers businesses with more than $500M revenue.
  - A business may not present an AI as human, and the disclosure must be in the same medium, so a phone line needs a spoken disclosure.
  - When a customer asks for a human, the business must make a good-faith effort to connect them within 15 minutes, or book an appointment within one business day, or call back within one business hour.
  - Holds are limited to 15 minutes at a time and one hour in total.
  - Fines are up to $5,000 for a first violation and $10,000 after that. There is no private right of action.
  - [HLC, 2026-11-18](https://www.hlc.com/en/publications/california-imposes-new-human-requirements-for-ai-customer-service); [PYMNTS](https://www.pymnts.com/news/artificial-intelligence/2026/california-puts-15-minute-clock-ai-customer-service-handoffs/)
- **[Regulation, bill only]** The federal bill S.2495, the Keep Call Centers in America Act (July 2025), would require AI disclosure at the start of each call and an immediate transfer to a US-based human on request. [congress.gov](https://www.congress.gov/bill/119th-congress/senate-bill/2495/text/is)
- **[Regulation, bill only]** H.R. 9619, the People-First Chatbot Act (July 2026), has similar terms. [AccountsRecovery](https://www.accountsrecovery.net/2026/07/14/new-bill-would-regulate-ai-chatbots-require-disclosure-and-human-transfer-option-in-customer-service-interactions/)
- **[Regulation, secondary]** EU AI Act Article 50 requires disclosure of AI interaction from 2026-08-02 unless it is obvious. For a phone agent that means the greeting. [Suprmind summary](https://suprmind.ai/hub/insights/voice-ai-hallucinations/). Primary text: [AI Act Art. 50](https://artificialintelligenceact.eu/article/50/) (not fetched in this session).

### Inferences
- There are two audiences with different main complaints:
  - **Callers** talk about outcomes: they were not understood, could not reach a person, or had to repeat themselves.
  - **Builders** talk about mechanisms: turn-taking, false barge-in, echo, latency, and framework bugs.
- The builder mechanisms are the causes behind the caller outcomes. Being cut off and being misheard both read to a caller as "it didn't understand me".
- Interruption and turn logic is fragile even in the two leading open frameworks. There are many 2026 LiveKit and Pipecat issues about false interruptions, resume logic, dropped history, and silent turn skips. Owning and testing that logic is a real differentiator, not a solved commodity.

### Gaps
- Reddit (r/AI_Agents, r/voiceAI, r/LocalLLaMA) could not be searched: the search tool refuses reddit.com. Builder evidence is from HN and GitHub only.
- I did not check the creation dates and fix status of most LiveKit and Pipecat issues, except agents-js #1009.
- I found no primary, named 2025-2026 incident of a voice agent stating a false policy. The examples are unnamed vendor anecdotes.
- The "46% abandon because misunderstood" figure is unverified against the original Five9 report.

---

## 2. What do measurements and studies say?

### Takeaway
Measured at the caller, hosted platforms take roughly 1.3-1.7 s at the median from end of speech to first audio (Openbenchmarks, through 2026-08-01). That is about 490 ms worse than the platforms report about themselves, and far from the roughly 200 ms gap in human conversation. One third-party study measured 0.7-0.85 s, so methods clearly disagree. Academic benchmarks show voice agents completing far fewer tasks than the same model in text: 26-51% against 85% in τ-Voice. Most duplex models interrupt on pauses (takeover rate about 0.93-0.99 in Full-Duplex-Bench v1). On entities, ASR is weak: alphanumerics average 53% and person names 44% even for the best five of 45 systems.

### Cited Findings

**Latency: human target vs measured vs claimed**
- **[Background, 2009]** Across 10 languages, the gap between turns in human conversation centres around 0-200 ms. [Stivers et al., PNAS 2009](https://www.pnas.org/doi/10.1073/pnas.0903616106)
- **[Academic, from snippet]** EVA-Bench says human inter-turn gaps centre near 200 ms and that no evaluated voice agent meets that target. This was reported in search snippets of the paper; I did not verify it in the full text. [arXiv 2605.13841](https://arxiv.org/abs/2605.13841)
- **[3rd-party benchmark, reported by Telnyx, a competitor]** Tested Media (March 2026; 500 production calls per platform; "end of caller speech to start of agent speech"; detection method not published):

  | Platform | Median | p95 |
  |---|---:|---:|
  | Retell | 680 ms | 920 ms |
  | Vapi (optimised setup) | 720 ms | 1,050 ms |
  | Bland | 850 ms | 1,180 ms |

  [Telnyx](https://telnyx.com/resources/voice-ai-agents-compared-latency)
- **[3rd-party benchmark, reported by Telnyx]** Openbenchmarks (calls through 2026-08-01; caller-side time to first audio byte):

  | Platform | Median | p95 |
  |---|---:|---:|
  | Telnyx | 1,296 ms | 1,856 ms |
  | ElevenLabs | 1,424 ms | 1,768 ms |
  | Bland | 1,520 ms | 2,248 ms |
  | Vapi | 1,558 ms | 2,008 ms |
  | Retell | 1,740 ms | 2,259 ms |

  Platform-reported figures ran about 490 ms below these caller-side measurements. [Telnyx](https://telnyx.com/resources/voice-ai-agents-compared-latency)
- **Conflict between the two studies:** Tested Media puts Retell at 680 ms and Openbenchmarks puts it at 1,740 ms. The clocks and methods differ, and Telnyx, which reports both, is a competitor that ranks first in Openbenchmarks.
- **[3rd-party, agent-layer mean only]** Cekura v1 (updated 2026-09-29) reports mean response times: LiveKit 2.59 s, GPT Realtime 1.58 s, Vapi 3.08 s, Retell 2.21 s, Telnyx 1.82 s, ElevenLabs 1.27 s. The start of its clock is not published. [Telnyx](https://telnyx.com/resources/voice-ai-agents-compared-latency)
- **[Vendor claim]** Vendors' own latency figures (all reported by [Telnyx](https://telnyx.com/resources/voice-ai-agents-compared-latency)):
  - ElevenLabs: about 75 ms, for the Flash TTS model only, not a full turn.
  - Bland: 400 ms, on its homepage, with no method.
  - Vapi: under 500 ms p50 and under 800 ms p95, which Vapi calls "a performance standard rather than a measured result".
  - Retell: as low as about 600 ms.
  - Twilio ConversationRelay: 491 ms p50 and 713 ms p95, from an internal test.
- **[Vendor-run benchmark]** Coval's speech-to-speech board (2026-11-09) ranks models by p95 voice-to-voice: PolyAI Dialog-RSN-1 at 1,101 ms (existing PolyAI customers only) and Gemini 3.8 Live at 1,253 ms. [Coval](https://www.coval.ai/blog/voice-ai-models-2026/)
- **[Hobby benchmark]** todoforai/voice-agent-bench, with a fixed mock LLM: medians of 862-2,113 ms across configurations, and OpenAI Realtime at 866 ms median and 1,644 ms p95. [GitHub](https://github.com/todoforai/voice-agent-bench/blob/master/results/RESULTS.md)
- **[Builder claim]** One HN builder reports about 400 ms end to end, from the phone going quiet to the first syllable, with Deepgram Flux, Groq (about 80 ms TTFT, "single biggest win") and Twilio, all colocated. [HN 47224295](https://news.ycombinator.com/item?id=47224295)

**Turn-taking and full-duplex research**
- **[Academic]** Full-Duplex-Bench v1 (March 2025):
  - On pause handling, most models had takeover rates of 0.934-0.985, meaning they took the turn when the user had only paused. Freeze-Omni scored 0.481-0.642 and Gemini Live was best at 0.255-0.310.
  - Moshi almost always took full turns instead of backchannelling.
  - Cascaded systems with explicit dialogue state had better interaction control, at the cost of latency.
  - These numbers come from search summaries of the paper. [arXiv 2503.04721](https://arxiv.org/abs/2503.04721)
- **[Academic]** An intent-conditioned turn-taking benchmark (2026) found the best model scored 0.47 against a human topline of 0.86. [arXiv 2609.27372](https://arxiv.org/html/2609.27372v1)
- **[Academic]** IHBench (2026-06-17) tested 27 audio-LM configurations. It scores recovery after six kinds of interruption, including whether the agent avoids re-delivering content the caller already heard. Closed-weight models degrade about 3.3 times more slowly as conversations grow; open-weight models lose ground on all three dimensions. [arXiv 2606.19595](https://arxiv.org/abs/2606.19595)
- **[Vendor claim, background, Dec 2024]** LiveKit says its open turn-detection model cut unintentional interruptions by 85%, at a 3% false-positive rate. [HN 42497868](https://news.ycombinator.com/item?id=42497868)
- **[Vendor claim]** Smart Turn v3:
  - Daily says it runs in about 12 ms on modern CPUs and supports 23 languages. [Daily](https://www.daily.co/blog/announcing-smart-turn-v3-with-cpu-inference-in-just-12ms/); [smart-turn README](https://github.com/pipecat-ai/smart-turn)
  - A third-party ONNX export of v3.2 reports about 92.9% accuracy on 1,000 Pipecat test clips. [Hugging Face](https://huggingface.co/soniqo/Smart-Turn-v3.2-ONNX)

**Task success: voice compared with text**
- **[Academic]** τ-Voice (2026-03-14; 278 tasks extending τ²-bench):
  - GPT-5 (reasoning) completes 85% of tasks in text.
  - Voice agents complete 31-51% under clean conditions and 26-38% under realistic conditions with noise and diverse accents, which keeps only 30-45% of the text capability.
  - 79-90% of failures come from agent behaviour.
  - [arXiv 2603.13686](https://arxiv.org/abs/2603.13686)
- **[Academic]** EVA-Bench (2026-05-13, revised 2026-09-09, EMNLP Findings; 213 scenarios, 12 systems):
  - No system exceeds 0.5 on both accuracy and experience pass@1.
  - The median gap between pass@k and pass^k is 0.44, a large gap between best-case and reliable behaviour.
  - Accent and noise perturbations cut scores by up to 0.314 on average.
  - [arXiv 2605.13841](https://arxiv.org/abs/2605.13841)

**ASR on numbers, names and entities**
- **[Vendor-run benchmark]** Hume's "Real World VoiceEQ" entity benchmark (2026-11-20; 3,292 English recordings, 3,257 entities in 27 categories, 711 speakers from 25 countries, 45 systems, exact match required):
  - Alphanumeric strings average 53% across all systems, and version numbers 66%.
  - Phone numbers, identifiers and codes reach 93-97% for the best five.
  - Person names reach 43.7% for the best five. Email addresses reach 63% for the best five and 16% across all systems.
  - Among the 37 systems with WER under 10%, entity accuracy ranges from 58% to 82%.
  - Entities of foreign origin lose about 14 points on average; for example Google Chirp 3 drops from 81.9% to 71.8%, and Deepgram Nova-3 from 70.6% to 54.0%.
  - Whisper is not reported.
  - [Hume](https://www.hume.ai/blog/asr-entity-accuracy-benchmark)
- **[Vendor claim]** AssemblyAI says custom vocabulary cuts entity error by about 61% for names and about 73% for technical terms. [AssemblyAI benchmarks](https://www.assemblyai.com/benchmarks)
- **[Academic]** ContextASR-Bench (2025) has more than 40k entries and more than 300k named entities across more than 10 domains, scored by named-entity WER. Headline numbers were not retrieved. [arXiv 2507.05727](https://arxiv.org/pdf/2507.05727)
- **[Academic, Jan 2025]** Whisper large-v3 produces recurring phrases on audio with no speech in it. The authors propose a "bag of hallucinations" filter. [arXiv 2501.11378](https://arxiv.org/html/2501.11378v1)
- **[Background, 2024]** In the "Careless Whisper" study, about 1.4% of Whisper transcriptions contained invented content. It was more likely during long pauses and non-vocal noise, and in aphasic speakers. [Cornell](https://www.news.cornell.edu/stories/2024/06/ai-speech-text-can-hallucinate-violent-language)
- **[Product's own prior measurement]** In the author's earlier Pay Bot project, speech got identifiers right 62% of the time and silently wrong 23%. [DESIGN.md, "Decisions"](/home/ubuntu/Companies/Projects/voice-desk/DESIGN.md)

**Consumer surveys** (details and links in section 1E)
- Gartner, 2026-08: 87% say a route to a human is essential.
- Five9, 2026-06: 83% repeat themselves after a transfer at least sometimes, and 71% want to know when it is an AI.
- Five9, 2025-03: 86% value a human more than speed.

### Inferences
- Three latency claims should be read differently:
  - Vendor marketing: 400-800 ms.
  - One third-party study of production calls: 680-850 ms median.
  - Another, measured caller-side: 1.3-1.7 s median.
- The roughly 490 ms gap between what platforms report and what callers measure means any honest latency claim has to be taken at the caller's ear, which is what voice-desk does.
- The research points away from latency as the worst problem. Even at acceptable latency, voice agents fail most tasks (τ-Voice, EVA-Bench). Most failures are in agent behaviour and in fragile entity transcription, and accents and noise make them worse.

### Gaps
- I found no independent, peer-reviewed measurement of voice-to-voice latency on Vapi, Retell, Bland, LiveKit or OpenAI Realtime. All the platform comparisons come through vendors.
- I found no 2025-2026 WER figures for Whisper `base.en` on telephone-band speech, accented speech, or spoken digit strings. That is the model voice-desk uses.
- I did not retrieve per-category turn-taking or latency numbers from τ-Voice or EVA-Bench full texts; only their abstracts.

---

## 3. Which problems are most severe and most frequent?

### Takeaway
Ranked by how severe each problem is and how often it happens:
1. Misunderstanding, especially of entities, with accents and in noise, leading to wrong actions or loops.
2. Turn-taking errors: being cut off, talked over, or interrupted by echo or noise.
3. Weak or blocked routes to a human, and lost context after a hand-off.
4. Unreliable agent behaviour, including made-up policies.
5. Latency.

After those come cost, testing and telephony, which are builder-side problems, and disclosure, which is a legal problem.

### Cited Findings (evidence behind the ranking)

| Rank | Problem | Severity evidence | Frequency evidence |
|---|---|---|---|
| 1 | Mishearing and misunderstanding (entities, accents, noise), then acting on it or looping | Wrong actions and abandoned calls. Gartner: only 27% retry after a bad experience ([Gartner](https://www.gartner.com/en/newsroom/press-releases/2026-09-02-gartner-finds-only-27-percent-of-customers-would-try-a-chatbot-again-after-a-negative-experience)). Taco Bell slowed its rollout ([PYMNTS](https://www.pymnts.com/artificial-intelligence-2/2025/taco-bell-reconsiders-voice-ai-after-seeing-mixed-results/)) | Names 43.7% and alphanumerics 53% correct ([Hume](https://www.hume.ai/blog/asr-entity-accuracy-benchmark)). Accent and noise cost up to 0.314 ([EVA-Bench](https://arxiv.org/abs/2605.13841)). Realistic conditions 26-38% task success ([τ-Voice](https://arxiv.org/abs/2603.13686)). Said to be the top reason 46% abandon AI ([CMSWire](https://www.cmswire.com/contact-center/contact-center-leaders-you-have-10-minutes/), unverified) |
| 2 | Turn-taking: cutting off on pauses, talking over, false barge-in from echo or backchannels | Users change how they speak ("intentionally um-ing"), and agents cut themselves off ([HN](https://news.ycombinator.com/item?id=47224295); [agents-js #1009](https://github.com/livekit/agents-js/issues/1009)) | Takeover rate 0.934-0.985 for most duplex models ([Full-Duplex-Bench](https://arxiv.org/abs/2503.04721)). The most common topic in builder threads, and many 2026 framework issues ([LiveKit](https://github.com/livekit/agents/issues/4615), [Pipecat](https://github.com/pipecat-ai/pipecat/issues/3643)) |
| 3 | No easy route to a human, or context lost at hand-off | 87% say it is essential ([Gartner](https://www.gartner.com/en/newsroom/press-releases/2026-08-04-gartner-survey-finds-87-percent-of-customers-say-companies-using-genai-for-customer-service-must-provide-access-to-a-human-agent0)). Now legally required in California from 2027 ([HLC](https://www.hlc.com/en/publications/california-imposes-new-human-requirements-for-ai-customer-service)) | 83% repeat themselves after a transfer ([Five9 2026](https://www.five9.com/news/news-releases/new-five9-research-ai-adoption-cx-hits-92-consumer-trust-still-depends-human)). Four in five have tried to get around an AI agent ([Master of Code](https://masterofcode.com/blog/ai-in-customer-service-statistics)) |
| 4 | Unreliable agent behaviour and made-up policies | Confident wrong answers carry legal liability (Air Canada, 2024, background) | 79-90% of failures come from agent behaviour ([τ-Voice](https://arxiv.org/abs/2603.13686)). pass@k minus pass^k is 0.44 ([EVA-Bench](https://arxiv.org/abs/2605.13841)). Named voice incidents are scarce |
| 5 | Latency and dead air | Moderate on its own; around 2 s callers think the line dropped ([Telnyx](https://telnyx.com/resources/voice-ai-agents-compared-latency), vendor) | Every turn: caller-side medians of 1.3-1.7 s on hosted platforms ([Telnyx/Openbenchmarks](https://telnyx.com/resources/voice-ai-agents-compared-latency)) |
| 6 | Cost per minute | Business viability | All-in $0.08-0.33/min against advertised $0.05 ([Bland](https://www.bland.ai/blog/voice-ai-platform-pricing-comparison-2026), competitor) |
| 7 | Hard to test before launch | Turns every other problem into a production incident | At least 11 testing vendors exist ([Speechmatics](https://www.speechmatics.com/company/articles-and-news/de-risk-your-voice-agent-11-best-voice-agent-testing-platforms)) |
| 8 | Telephony audio (8 kHz) and integration bugs | Silent failures ([pipecat #3844](https://github.com/pipecat-ai/pipecat/issues/3844)) | Every PSTN call; +8-12% absolute WER (vendor estimate) ([Deepgram](https://deepgram.com/blog/noise-robust-speech-recognition-techniques)) |
| 9 | AI disclosure | Legal (AB 1609, EU AI Act Art. 50) | 71% want to know ([Five9 2026](https://www.five9.com/news/news-releases/new-five9-research-ai-adoption-cx-hits-92-consumer-trust-still-depends-human)) |

### Inferences
- The ranking is a judgement. No single source measures the frequency of every failure mode on the same calls.
- Ranks 1-2 rest on the most independent evidence (academic benchmarks plus many builder reports).
- Rank 3 rests on surveys, most of them vendor-sponsored, and is now backed by law.
- Latency ranks lower in severity than its place in marketing suggests. Callers rarely name it, and the research shows task failure even when latency is acceptable. It is still the most frequent, since it happens on every turn.

### Gaps
- I found no field data, such as production call logs across companies, on how often each failure happens per call.
- I found no caller survey that splits voice-agent complaints into latency, interruption and understanding.

---

## 4. Does voice-desk solve each problem?

### Takeaway
voice-desk is strong on what it was built to own:
- Barge-in: 193 ms median to silence, 0 of 8 missed.
- Echo self-interruption: a double-talk check took pauses from 61 and 45 per call to 0.
- Never acting on an unconfirmed number: enforced in code, 0 wrong numbers acted on.
- Remembering only what was heard, observability, and pre-launch testing with a real-time simulated caller.

It partly addresses latency (1,279 ms median with a 400 ms stand-in model and no network), cutting callers off, noise, names, hand-off and made-up policies.

It misses five problems that rank highly in the evidence:
- Accents and speech diversity.
- Telephone audio and PSTN transfer: it runs in the browser only and its transfer is a stub.
- AI disclosure: the greeting does not say it is an AI.
- Multilingual callers.
- Any measurement with a real LLM. Agent behaviour is the largest cause of failure in τ-Voice, and voice-desk has not measured it.

### Cited Findings (problem by problem)

Verdicts: **Addresses**, **Partly**, **Misses**. Section names refer to [README.md](/home/ubuntu/Companies/Projects/voice-desk/README.md) unless noted.

| # | Problem (from the evidence above) | Verdict | What voice-desk does (cite) | What closing it would take |
|---|---|---|---|---|
| 1 | Not stopping when interrupted, talking over the caller | **Addresses** (in simulation) | Barge-in pauses after 200 ms of caller speech, then words confirm a `stop`, cancel the model stream and trim history ("How a call works", step 10). Run 2: interruption to silence 193 ms median, 289 ms max; 0 missed of 8 ([RESULTS.md](/home/ubuntu/Companies/Projects/voice-desk/RESULTS.md), Run 2) | More interruptions (8 is a small sample); real people on a real microphone; network jitter |
| 2 | Backchannel or cough stopping the agent | **Partly** | "uh-huh" and coughs `resume` (step 10; Departure 3). Run 2 had 1 false stop: Whisper wrote "aha", which was not on the backchannel list, so the caller never heard the status. Fixed by adding words, not re-measured (RESULTS Run 2, "What went wrong" #2) | A backchannel test that does not depend on a fixed word list, for example a small audio or text classifier like LiveKit's adaptive mode ([LiveKit docs](https://docs.livekit.io/agents/logic/turns/)); a set of backchannel variants and a re-measurement |
| 3 | Agent hearing its own echo and interrupting itself | **Partly, strong in simulation** | Browser echo cancellation "all" plus a Geigel-style double-talk check against the playback level (step 10; Departure 12). Pauses at −22 dB synthetic echo went from 61 and 45 per call to 0; a real interruption over echo was caught in 189-255 ms (RESULTS). This is the exact failure in [agents-js #1009](https://github.com/livekit/agents-js/issues/1009) | Test with real speakers, a laptop speakerphone, and browser echo cancellation that fails; PSTN line echo; check that a quiet caller over loud playback is not missed by the 15 dB rule (my inference) |
| 4 | Cutting the caller off mid-sentence (turn detection) | **Partly** | A silence-plus-text rule (550 ms, or 1,400 ms on a trailing "and"/"so"/"um") (step 4), and cut-off recovery that undoes the agent's turn and reopens the caller's (step 5; Departure 6). 0 false cut-offs in both runs, including a 900 ms pause. Smart Turn v3 is wired in but not measured (RESULTS "Not measured yet") | Only one pause scenario was tested. Add pauses over 1.4 s while thinking, numbers read in groups ("44… 71"), and short answers. Measure Smart Turn and silence alone on the 20 calls (the commands are in RESULTS). Pass the agent's speaking state to the end-of-turn decision, the gap a Smart Turn maintainer pointed out ([smart-turn #18](https://github.com/pipecat-ai/smart-turn/issues/18)) |
| 5 | Mishearing numbers or order IDs and acting on them | **Addresses** for digit-only IDs | Read-back is enforced in code: the tool will not run until the caller confirms, and "no, it's …" restarts it (step 8; Departure 8). 0 wrong numbers acted on in both runs. The caller's own slip, 4471 corrected to 4472, was caught (RESULTS Run 2) | Run 2 had no real mishearings, so the read-back's recovery is shown only with scripted mishearings. IDs are digits only ("Order numbers are digits only" in the `agent.py` SYSTEM prompt), so **alphanumeric IDs, emails and postcodes are not handled** (the weakest category at 53% in [Hume](https://www.hume.ai/blog/asr-entity-accuracy-benchmark)). Confirmation is a yes/no regex that counts "uh-huh", "right" and "sure" as yes (`agent.py`), a false-confirm risk (my inference). Add letter-by-letter capture, DTMF keypad entry, and a checksum or format check against the order system |
| 6 | Mishearing names | **Partly, failed in testing** | A name and date are read back before a booking lookup (step 8). But in Run 2 Whisper `base.en` wrote "Priya Shah" as "a pre-asshot", so there was no name to read back and the call did not complete; nothing wrong was looked up (RESULTS Run 2, "What went wrong" #1) | Spelling mode (letter by letter or NATO alphabet); contextual biasing (Whisper `initial_prompt` or hotwords seeded with booking names); a larger or entity-strong ASR model (names are 43.7% even for the best five in [Hume](https://www.hume.ai/blog/asr-entity-accuracy-benchmark)); look up by another key such as phone number or order number |
| 7 | Low confidence and ASR hallucination on silence or noise | **Partly** | Confidence = exp(avg_logprob) × (1 − no_speech_prob); below 0.4 the agent asks the caller to repeat (step 6; `engines/asr.py`, `call.py`). Three wordless sounds raise the detection threshold (step 14) | The 0.4 threshold is not calibrated or measured. There is no filter for known Whisper hallucination phrases ([arXiv 2501.11378](https://arxiv.org/html/2501.11378v1)). Measure false transcripts on noise-only and silence audio |
| 8 | Background noise | **Partly** | Adaptive noise floor and threshold rise (step 14). Street and white noise to 5 dB under the caller: 8 of 9 test calls, as in a quiet room. Talkers behind the caller (babble 10 dB under: 30 false stops, 5 of 9 completed; 5 dB: none) and a television (none completed) are not survived. DTLN noise suppression, built and measured, did not help (RESULTS, 2026-12-05) | A voice detector that knows the caller's voice, or an interruption model like LiveKit's adaptive mode; recorded noise and rooms; τ-Voice-style "realistic condition" testing ([arXiv 2603.13686](https://arxiv.org/abs/2603.13686)) |
| 9 | Accents and diverse or impaired speech | **Misses** | Every test call uses one synthetic caller voice (Piper `en_GB-alan-medium`); `base.en` is English only (RESULTS Run 2; DESIGN "In scope: one language") | A test set with several accents and real recorded speakers; report accuracy by accent. Accent and noise cost up to 0.314 in [EVA-Bench](https://arxiv.org/abs/2605.13841) |
| 10 | Latency and awkward pauses | **Partly** | Every stage streams, speech goes out sentence by sentence, and a bridge line is spoken the moment a lookup starts (steps 3, 7). Run 2: 1,279 ms median, 1,723 ms p95; 12 of 49 answers over the 1.5 s budget; with a 400 ms stand-in model and **no network**. Most of the extra time is Whisper re-transcribing (RESULTS Run 2). RESULTS estimates about 1.4 s with an 826 ms model on the stand-in run | That is comparable to, not better than, the caller-side medians of 1.3-1.7 s measured for hosted platforms ([Openbenchmarks via Telnyx](https://telnyx.com/resources/voice-ai-agents-compared-latency)), and it does not yet include network or a real model. Closing it would take streaming ASR, starting the model on a stable partial transcript, a GPU or faster ASR, and measuring a real model, network and telephony |
| 11 | Dead air: caller thinks the line dropped | **Addresses** | The bridge line at tool start (step 7; Departure 7); "Are you still there?" after 8 s, then a goodbye (step 13) | None beyond measuring the length of silences during slow tools |
| 12 | State after an interruption, and race conditions | **Addresses** | History keeps only what was heard, cut at the last whole word with "[the caller interrupted here]" (step 11; Departure 4). The interrupting speech starts the next turn (step 10). Tools gated on confirmation cannot fire from a turn that was barged in. This covers the HN "barged-in confirmation still triggered booking" bug ([HN](https://news.ycombinator.com/item?id=47224295)) and IHBench's "do not repeat what was heard" ([arXiv 2606.19595](https://arxiv.org/abs/2606.19595)) | Note that `transfer` cannot be interrupted (step 12). Measure re-delivery and recovery with a real model, as IHBench does |
| 13 | No easy route to a human; context lost at hand-off | **Partly** | `transfer` runs on any request for a person, when the question is beyond the tools, or after a tool failure, with a one-sentence summary (step 12; `agent.py` SYSTEM; `policy.py`). 2 of 2 expected hand-offs happened (RESULTS) | **The transfer is a stub**: `desk.py` records the summary and returns `{"transferred": true}`. There is no call bridge, queue, hold-time limit, callback or business-hours logic, all of which AB 1609 will require from covered businesses ([HLC](https://www.hlc.com/en/publications/california-imposes-new-human-requirements-for-ai-customer-service)). A one-sentence summary does not prevent the "83% repeat themselves" problem ([Five9 2026](https://www.five9.com/news/news-releases/new-five9-research-ai-adoption-cx-hits-92-consumer-trust-still-depends-human)). Pass the transcript, the confirmed IDs and the tool results to the human, and integrate a real SIP or contact-centre transfer |
| 14 | Hallucinated policies and confident wrong answers | **Partly** | Answers come from tools: the prompt says "Never guess an order's status" (`agent.py`), and help articles answer policy questions (`search_articles`). In Run 2, though, a delivery question got the returns article, now fixed for that case (RESULTS Run 2, #3) | `search_articles` always returns the best-scoring article even when nothing matches (`desk.py`, `scored[:1]`). The prompt has no rule to answer policy only from article text or to transfer when nothing matches. **No real model has been measured** (README Departure 10). Add a relevance threshold with "I'll pass you to a colleague", read the article text verbatim, and test a real model on adversarial policy questions |
| 15 | Agent-behaviour failures on tasks (the main cause in τ-Voice) | **Misses (not measured)** | Both runs use the rule-based stand-in agent (RESULTS header) | Run the 20 calls, and a larger τ-Voice-style task set, with Haiku or another real model; report task success and pass^k ([EVA-Bench](https://arxiv.org/abs/2605.13841)) |
| 16 | Cost per minute | **Partly** | VAD, ASR and TTS run locally, so speech cost is flat and audio stays on the server (DESIGN "Local speech models"). The LLM is still billed per token | No cost per minute or concurrency per CPU has been measured; there is no telephony cost because there is no telephony. Publish cost per call with a real model and the number of concurrent calls per core |
| 17 | Hard to test voice agents before launch | **Addresses (for its own pipeline)** | 20 scripted calls run in real time against a simulated caller and phone, measured at the caller: time to first audio, interruption to silence, false cut-offs, false stops, misheard and acted-on numbers ("The test calls and what is measured"); 39 tests and CI (README "Tests"). This is the gap that the testing vendors exist to fill ([Speechmatics list](https://www.speechmatics.com/company/articles-and-news/de-risk-your-voice-agent-11-best-voice-agent-testing-platforms)) | Synthetic TTS caller, one voice, 20 calls, no simulated caller driven by an LLM, no replay of real calls, no regression thresholds that block CI on latency or false-stop counts |
| 18 | Seeing what the agent heard and why a call went wrong | **Addresses** | The call log shows each turn, what was heard against what was not (struck through), read-backs confirmed or corrected, barge-ins, tool calls and stage timings ("The console", Call log; Departure 14). This is what the HN builder asked for ("visibility into what the agent heard") ([HN](https://news.ycombinator.com/item?id=47224295)) | Nothing major missing; production would need retention and privacy controls |
| 19 | Telephone audio (8 kHz, PSTN, SIP) | **Misses** | Browser only, over a WebSocket (Departure 13); telephone audio is "After the first version" (DESIGN) | A SIP or Twilio media-stream gateway at 8 kHz μ-law, re-measuring ASR and turn detection at 8 kHz (Smart Turn v3 breaks silently there: [pipecat #3844](https://github.com/pipecat-ai/pipecat/issues/3844)), DTMF entry for IDs, and PSTN latency in the budget |
| 20 | AI disclosure | **Misses** | The greeting is "Hi, you're through to the support desk. How can I help?" (`call.py` GREETING); it does not say the caller is talking to an AI | A one-line fix: say it is an automated assistant in the greeting. Required in voice by AB 1609 for covered businesses from 2027 ([HLC](https://www.hlc.com/en/publications/california-imposes-new-human-requirements-for-ai-customer-service)) and by EU AI Act Art. 50 ([summary](https://suprmind.ai/hub/insights/voice-ai-hallucinations/)); 71% of consumers want to know ([Five9 2026](https://www.five9.com/news/news-releases/new-five9-research-ai-adoption-cx-hits-92-consumer-trust-still-depends-human)) |
| 21 | Multilingual callers | **Misses** | One language, by design (DESIGN "In scope"; "After the first version: a second language") | A multilingual ASR, TTS and turn model (Smart Turn v3 supports 23 languages: [smart-turn](https://github.com/pipecat-ai/smart-turn)), plus language detection |
| 22 | Production robustness: network jitter, WebRTC, scale, framework-level bugs | **Misses (out of scope)** | WebSocket rather than WebRTC, no login, bound to 127.0.0.1, one machine, network not measured ("Running on a remote server"; Departure 13; RESULTS "Not measured yet") | WebRTC transport, authentication, load and concurrency tests, region routing (the HN builder saw 150-250 ms from the Twilio edge: [HN](https://news.ycombinator.com/item?id=47224295)) |

### Inferences
- **Where voice-desk is ahead of typical builder pain:**
  - Read-back enforced in code rather than in the prompt. Its guarantee of no wrong numbers acted on is a code property, tested against deliberately misheard digits.
  - History cut at the last word heard.
  - Cut-off recovery.
  - A double-talk check informed by the playback level.

  These target exactly the bugs reported in LiveKit and Pipecat during 2026: phantom false interruptions, history dropped on resume, agents cutting themselves off from echo, and duplicate generations per turn.
- **Its biggest exposure on the ranked list:**
  - **Rank 1, understanding.** One synthetic voice, Whisper `base.en`, no accent testing, digit-only IDs, and a name already failed in testing.
  - **Rank 3, the route to a human.** The transfer is a stub, with no real bridge or AB 1609-style timing.
  - **Rank 4, agent behaviour.** No real model has been measured.
- **Latency.** Its measured 1.28 s median, without network and with a fast stand-in model, is in the same band as hosted platforms measured at the caller (1.3-1.7 s). It is not clearly better. Its edge is that the number is honest, taken at the caller's ear, rather than vendor-reported.
- **Cheapest high-value fixes, in order:**
  1. An AI disclosure line in the greeting.
  2. A relevance threshold in `search_articles`, with a transfer fallback.
  3. A spelling or DTMF fallback for names and IDs.
  4. A richer hand-off payload.
  5. A measured run with Haiku 5.5.
  6. A multi-voice, multi-accent test set.

### Gaps
- None of voice-desk's numbers come from real human callers, real browser echo cancellation, a real LLM, network, or telephony (RESULTS "Not measured yet"). Every verdict of "Addresses" above is in simulation only.
- I did not run the project or its tests. The product facts come from README, DESIGN and RESULTS, plus reading `call.py`, `agent.py`, `desk.py` and `engines/asr.py`.
- I found no published per-call false-interruption or false-cut-off rates for Vapi, Retell, Bland or LiveKit to compare with voice-desk's 0-1 per 20 calls.
