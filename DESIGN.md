# Voice Desk

A voice support agent: speech in, tool calls, speech out, and it stops talking the moment the caller interrupts.

**Stack:** Python, FastAPI, WebSockets, Silero VAD, faster-whisper, Piper

> This is the design this project is built from. It is the same text the portfolio shows for this project.

---

# Overview

## What it is
A voice support agent. The caller speaks, the agent looks things up with tools and answers in speech, and it stops talking the moment the caller interrupts.

## The problem
Most voice bots feel slow, and they talk over people. The caller says something, waits two or three seconds, and then cannot stop the bot once it has started down the wrong path. People hang up.

## How it works, in short
Audio from the caller streams to the server. A voice detector marks where speech starts and stops. Speech-to-text runs while the caller is still talking, so the words are ready when they finish. The agent starts answering as text straight away, and each finished sentence is turned into audio and sent back at once. All through playback the server keeps listening. If the caller speaks, playback stops, the rest of the answer is thrown away, and the agent remembers only the part the caller actually heard.

## What it covers
- Audio both ways over one WebSocket
- Voice detection and end-of-turn detection
- Streaming speech-to-text, with partial text
- An agent with tools for lookups, and a hand-off to a person
- Speech sent back sentence by sentence
- Interruption that stops playback within a fraction of a second
- A read-back before acting on any number or name
- A time budget for each stage, measured and published

## At a glance
| | |
|---|---|
| Input | A caller's voice |
| Output | A spoken answer, or a hand-off to a person |
| Stack | Python, FastAPI, WebSockets, Silero VAD, faster-whisper, Piper |
| Judged by | Time to first audio, and time from interruption to silence |

## Where it stands
Designed end to end. The speech parts reuse what I measured while building Pay Bot, which already takes spoken requests.

---

# Architecture

## The parts

- Caller (a person)
- Audio gateway
- Speech to text, and turn detection
- Agent, with lookup tools
- Text to speech
- Reply audio
- Barge-in detector

## How they connect

- Caller -> Audio gateway  (audio)
- Audio gateway -> Speech to text, and turn detection
- Speech to text, and turn detection -> Agent, with lookup tools  (turn)
- Agent, with lookup tools -> Text to speech  (sentences)
- Text to speech -> Reply audio
- Speech to text, and turn detection -> Barge-in detector  (speech during playback)
- Barge-in detector -> Text to speech  (stop)

Audio comes in on the left and the reply goes out on the right. The detector hears the caller speak during playback and stops the speech at once.

## What each part does
- **Audio gateway.** One WebSocket per call. It carries audio frames in and audio chunks out, and the small control messages: stop, and played.
- **Speech to text.** The voice detector and faster-whisper. It produces partial text while the caller speaks, and decides when the turn has ended.
- **Agent.** A short loop with tools. Its answer streams out as text.
- **Text to speech.** Piper, one sentence at a time, each sentence cut into numbered chunks.
- **Barge-in detector.** Listens to the caller's audio while the agent is speaking, and raises a stop.

## What crosses each arrow
- **Caller to gateway.** Audio frames, with the echo of the agent's own voice already removed by the browser.
- **Speech to text to agent.** One finished turn, as text.
- **Agent to text to speech.** Sentences, as soon as each is complete.
- **Detector to text to speech.** A stop, which also cancels the rest of the model's answer.

---

# Technical

## A turn, step by step
1. **Capture.** The browser records the microphone with echo cancellation on and sends small audio frames over a WebSocket.
2. **Voice detection.** On the server, a voice detector (Silero VAD) marks each frame as speech or not.
3. **Partial transcript.** While the caller speaks, speech-to-text (faster-whisper) runs on the audio so far, a few times a second. Text that stays the same across two passes is treated as settled.
4. **End of turn.** The turn ends when there has been enough silence and the text so far reads as finished. A trailing "and" or "so" earns a longer wait.
5. **Agent.** The agent receives the turn. It may call a tool. It begins to stream its answer as text.
6. **Slow tools.** If a lookup is taking long, the agent says a short holding line, so the caller is not left in silence.
7. **Speech.** As soon as a sentence is complete, text-to-speech (Piper) turns it into audio, and the audio is streamed back in numbered chunks.
8. **Playback.** The browser plays the chunks and tells the server which ones have been played.
9. **Interruption.** If the voice detector hears the caller for long enough during playback, the server tells the browser to stop, cancels the speech and the model's remaining output, and starts a new turn.
10. **Memory.** The conversation history keeps only the sentences whose audio was played. What was cut off is forgotten.

## The time budget for one answer
| Stage | Target |
|---|---|
| Silence needed to end a turn | 500 to 700 ms |
| Final transcript after the end of speech | 150 to 200 ms |
| First words from the model | 300 to 400 ms |
| First sentence complete | 200 ms |
| First audio from text-to-speech | 150 ms |
| Network, both ways | 50 ms |
| **End of speech to first audio** | **under 1.5 seconds** |
| **Interruption to silence** | **under 300 ms** |

For comparison: in my Pay Bot measurements the same speech stack reached first audio in 1.98 seconds on a 6 GB laptop card, and a 2026 benchmark of hosted voice platforms reported medians between 1.7 and 3.2 seconds a turn. Under 1.5 seconds is an honest target, not a promise.

## The tools the agent has
| Tool | What it does |
|---|---|
| lookup_order | Order status by number |
| find_booking | A booking by name and date |
| search_articles | Help articles for a question |
| transfer | Hands the call to a person, with a summary |

## What it keeps
| Table | Fields |
|---|---|
| calls | started, ended, how it ended |
| turns | caller text, agent text, which sentences were played |
| timings | one row per stage per turn, in milliseconds |
| tool calls | tool, arguments, result, milliseconds |

## Decisions, and what I turned down
- **Stream every stage.** Waiting for a whole transcript and then a whole answer makes a call feel dead.
- **Speak by the sentence.** A sentence is the smallest unit that still sounds natural, and it is easy to cancel.
- **Echo cancellation is required.** Without it the agent hears its own voice from the speaker and interrupts itself.
- **A stricter test for interruptions.** A cough should not stop the agent. Speech has to last about 200 ms before it counts, which costs a little speed and removes most false stops.
- **Remember only what was heard.** If the history kept the whole answer it meant to give, the agent would refer to things the caller never heard.
- **Read back numbers.** In my Pay Bot tests, speech got identifiers right 62% of the time and silently wrong 23%. So an order number is always repeated back before it is used.
- **Local speech models.** Cost per call stays flat and the audio does not leave the server.
- **I turned down a hosted voice framework for this build.** In production I would likely use one. Here the point is to own and measure every stage.

## When things go wrong
| What happens | What the agent does |
|---|---|
| The transcript is uncertain | Asks the caller to repeat. It does not guess |
| A tool is slow | Says it is checking |
| A tool fails | Apologizes once and offers a hand-off |
| Background noise keeps triggering the detector | The threshold rises for that call |
| The caller says nothing | One prompt, then a polite end |

---

# Build

## Build order
| Stage | What I build | It is done when |
|---|---|---|
| 1 | Audio in and out over a WebSocket, with nothing in between | My own voice comes back with a measured delay |
| 2 | Voice detection and streaming speech-to-text | Partial text appears while I am still speaking |
| 3 | Text-to-speech by the sentence | A typed paragraph is spoken with the first audio inside the budget |
| 4 | The agent and two tools | A spoken question about an order gets a spoken answer |
| 5 | End-of-turn detection | Pauses in the middle of a sentence no longer cut me off |
| 6 | Interruption, and history that matches what was played | I can cut in, and the agent answers the new question correctly |
| 7 | Timing on every stage, and the test calls | The table below is published |

## How it is measured
A set of 20 scripted calls, recorded as audio and played into the system, so every run hears the same thing. Half include an interruption. Some have background noise.

| Number | How it is counted |
|---|---|
| Time to first audio | End of the caller's speech to the first audio sent, median and 95th percentile |
| Interruption to silence | First interrupting sound to playback stopped |
| Errors on numbers and names | Per call, before and after read-back |
| False interruptions | Stops triggered by noise or echo |
| Calls completed | Finished without a hand-off, and with the right answer |

The numbers are published with the hardware they were measured on.

## After the first version
- A second language
- Telephone audio, which is narrower and noisier than a browser microphone

## Reading behind this design
- [Turn detection and interruption handling](https://livekit.com/blog/turn-detection-and-interruption-handling): why silence alone is not enough to end a turn

---

# Product

## The problem
A caller wants to know where an order is. The bot answers after a long pause, starts reading out a policy, and cannot be stopped. The caller gives up and asks for a person, which is what the bot was meant to prevent.

## Who it is for
Support teams with simple, repeated calls: order status, booking changes, account questions.

## How someone uses it
A caller asks where their order is and gives a number. The agent repeats the number back, looks it up, and answers within about a second and a half. Half way through the answer the caller says the number was wrong. The agent stops at once and takes the new number. If the question is beyond it, it says so and passes the call to a person with a short summary.

## In scope
- One language to begin with
- Lookups through tools
- A hand-off to a person

## Left out on purpose
- Taking payments by voice
- Outbound calls

## How success is judged
- Time to first audio, and how fast it stops when interrupted
- The share of calls finished without a hand-off
- Wrong numbers acted on, which should be none

## Risks
| Risk | What stands in the way |
|---|---|
| Mishearing a number or a name | Read-back before any action |
| The agent interrupting itself | Echo cancellation, and a minimum length for an interruption |
| Cutting the caller off mid-sentence | End-of-turn detection that reads the text, not only the silence |
| A slow answer | A budget for each stage, measured on every call |

## What already exists
Pipecat and LiveKit Agents are open frameworks for this, and there are hosted platforms. This build goes without them on purpose, so that each stage's delay is something I measured and can explain.
