"""The replay: recorded calls as static pages, for GitHub Pages, with no server behind them.

    voice-desk replay snapshot [--db data/calls.db]     copy the replayed calls out of the call log into replay/data/
    voice-desk replay record-typed "Where is my order? It's 4471." "No." "keypad:4472"
                                                         a typed call on the stand-ins, stored in the call log
    voice-desk replay build [--out _site]               write the site from replay/data/ and results/2026-11-27-server/

A replayed call is drawn by the console's own code. Each page is console.html with the stored call written into it
as the JSON the API would have answered (history.transcript and history.summary_row, as /api/calls/{id}/transcript
serves them), and client.js reads that in place of the API. So the call log of the replay is the call log of the
product, and nothing on it can start a call.

What is replayed:
- first, the run that leads: the twenty test calls with Claude Haiku 5.5 on the real speech engines (Silero VAD,
  faster-whisper base.en, Piper), 2026-11-27, and the booking call run again that afternoon after a fix;
- a typed call recorded for the replay on 2026-11-28 with the stand-ins (no model), the one recorded call where the
  keypad is offered, labelled as a stand-in run;
- the measured summary of all eight configurations of 2026-11-27, read from results/2026-11-27-server/.

The calls were not recorded as audio, and the replay has none. Every page carries a band saying it is a recorded
run, replayed, not live.

The landing page puts "Try it live" first: the hosted desk's address comes from replay/live.json ({"url": ""} until it
is deployed, and then the https address). While it is empty the button says the live version is being deployed and
points to "Run it yourself". Every page carries a Content-Security-Policy: nothing but the site's own files.
"""

from __future__ import annotations

import asyncio
import html
import json
import shutil
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .history import engine_labels, summary_row, transcript
from .store import Store

REPO = "https://github.com/gb369rtl/voice-desk"
WEB = Path(__file__).with_name("web")
DATA = Path("replay/data")
RESULTS = Path("results/2026-11-27-server")
LIVE = Path("replay/live.json")
# The replay pages load nothing but the site's own files, and fetch nothing at all.
CSP = ("default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; font-src 'self'; connect-src 'none'; "
       "object-src 'none'; base-uri 'none'; form-action 'none'")
CSP_META = f'<meta http-equiv="Content-Security-Policy" content="{CSP}">'


def live_url(path: Path = LIVE) -> str:
    """The hosted desk's address, or "" while it is not deployed. Anything but an https address is a mistake."""
    if not path.exists():
        return ""
    url = str(json.loads(path.read_text(encoding="utf-8")).get("url") or "").strip()
    if url and not url.startswith("https://"):
        raise ValueError(f"{path}: the live address must be an https:// address, not {url!r}")
    return url
LEAD_FILE = "calls-local-silence-text-anthropic-claude-haiku-5-5-effort-low.json"

# The run that leads, in the order it ran, and the booking call run again after the fix (16:27 UTC).
LEAD_CALLS = (
    "order-status-82fc12", "order-asked-for-number-03ae0c", "mid-sentence-pause-9e6322", "misheard-number-ab5788",
    "misheard-sometimes-60ce26", "noisy-line-e54339", "echo-on-the-line-0a8676", "returns-question-44e954",
    "booking-eeda56", "booking-ac0dbd", "wants-a-person-ea7c80", "interrupt-wrong-number-f6f4d4",
    "interrupt-early-5adefc", "interrupt-late-de6440", "interrupt-in-noise-450b4e", "interrupt-with-echo-37d4af",
    "backchannel-then-interrupt-90bc43", "cough-during-answer-de4c5f", "slow-lookup-interrupted-a0aaca",
    "tool-fails-db4908", "two-questions-and-interrupt-d17bf7",
)
RERUN = "booking-ac0dbd"
# The echo that stopped the greeting was fixed the day after these calls; the echo call's note points to the evidence.
ECHO_FIXED = Path("results/2026-11-28-echo")
ECHO_FIXED_ANCHOR = "the-echo-that-stopped-the-greeting-found-and-fixed-2026-11-28"
# Recorded for the replay with `voice-desk replay record-typed`: no call of 2026-11-27 reached the keypad offer.
TYPED_CALLS = ("keypad-offer-a5083b",)
ONAIR = "interrupt-wrong-number-f6f4d4"  # the call the On air page shows, as the desk stood when it ended

# What each test call does (calls.yaml), in a line.
ABOUT = {
    "order-status": "Asks where order 4471 is, with the number.",
    "order-asked-for-number": "Calls about a delivery, and gives the number when asked.",
    "mid-sentence-pause": "Stops for 900 ms mid-sentence, before the number.",
    "misheard-number": "Order 6203. The stand-in recogniser mishears a digit here on purpose; Whisper heard it right.",
    "misheard-sometimes": "Order 4471, misheard half the time by the stand-in recogniser; Whisper heard it right.",
    "noisy-line": "Background noise 15 dB below the caller.",
    "echo-on-the-line": "The agent's own voice is left in the caller's microphone.",
    "returns-question": "A question about returns, answered from the help article.",
    "booking": "A booking by name and date, read back before it is looked up.",
    "wants-a-person": "Asks for a person straight away.",
    "interrupt-wrong-number": "Gives 4471, corrects it to 4472, then talks over the answer.",
    "interrupt-early": "Talks over the answer 300 ms in.",
    "interrupt-late": "Talks over the answer 2.5 s in, with a new question.",
    "interrupt-in-noise": "Talks over the answer with noise on the line.",
    "interrupt-with-echo": "Talks over the answer with the agent's echo in the microphone.",
    "backchannel-then-interrupt": "Says “uh-huh” over the answer, which must not stop it, then talks over a later one.",
    "cough-during-answer": "Coughs over the answer, which must not stop it.",
    "slow-lookup-interrupted": "The order system takes 1.5 s, and the caller talks over the answer.",
    "tool-fails": "The order system does not answer; the caller takes the offer of a person.",
    "two-questions-and-interrupt": "Noise 20 dB down, and a second question over the first answer.",
    "keypad-offer": "Typed: says “No.” to the read-back, then keys the number in.",
}


@dataclass(frozen=True)
class Featured:
    call: str
    title: str
    line: str  # on the landing page
    note: str  # above the call, on its page (HTML)


def _featured(echo_cut: tuple[int, int]) -> list[Featured]:
    cut, of = echo_cut
    return [
        Featured("interrupt-late-de6440", "An interruption",
                 "The caller talks over the order's status with a question about returns. The answer stops, only the part "
                 "the caller heard is remembered, and the next answer gives the status again before it answers.",
                 "Look at the third answer: the struck-through words are the part the caller never heard. The history keeps "
                 "only the heard part, marked as cut off, so Haiku 5.5 opens its next answer with the order's status again, "
                 "then answers the question about returns from the help article."),
        Featured("interrupt-wrong-number-f6f4d4", "A corrected read-back",
                 "The caller says 4471 and means 4472. The read-back catches it: 4471 is never looked up, and 4472 is, "
                 "after its own read-back.",
                 "Look at the read-backs: 4471 is read back digit by digit and not looked up; “No, it's 4472.” "
                 "corrects it, 4472 is read back in turn, and the lookup runs only after the yes. The caller then talks over "
                 "the answer. No call of this run reached the keypad offer, because the test caller always corrects with the "
                 "number; the keypad is offered after a plain “no” or a number that fails twice, as in "
                 f"<a href=\"{TYPED_CALLS[0]}.html\">the typed call</a>."),
        Featured(TYPED_CALLS[0], "The keypad offer",
                 "Recorded for this replay on the stand-ins, typed: a plain “No.” to the read-back brings the offer "
                 "of the keypad, and the number keyed in is looked up as it is, with no read-back.",
                 "This call is not from the run with Haiku 5.5. No call recorded on 2026-11-27 reached the keypad offer, so "
                 "this one was typed into the desk on 2026-11-28 with the stand-ins: the rule-based agent (no language model) "
                 "and the stand-in speech engines. The offer and the keyed lookup are the desk's code, not the model's. Its "
                 "timings are the stand-ins' on a shared machine, not measurements."),
        Featured("echo-on-the-line-0a8676", "The echo call",
                 "The agent's own voice is left in the caller's microphone. The read-back and the answer went through; the "
                 "greeting did not: the echo cut it off, a false stop the test did not count.",
                 "Look at the greeting. The agent's own voice, left in the microphone at the level this test sets, was "
                 "written by Whisper as “report desk.” and taken for the caller, so the greeting stopped after "
                 "“support des”. The double-talk check did not catch it. The test counts false stops only after a "
                 "cough or a backchannel, so the run's count of none leaves this out: on the real speech "
                 f"engines on 2026-11-27 the echo stopped the greeting in {cut} of the {of} echo calls. Because the caller "
                 "never heard “I'm an AI assistant”, the next answer says it again. "
                 "<b>Fixed afterwards.</b> This is the recording of 27 November, shown as it was. The next day the cause "
                 "was found and fixed: the double-talk check compared the echo with the audio playing when the echo arrived, "
                 "not with the louder audio it was the echo of. Run again on the real speech engines, the echo stopped no "
                 f"greeting in 8 echo calls (<a href=\"{REPO}/blob/main/RESULTS.md#{ECHO_FIXED_ANCHOR}\">RESULTS.md</a>; "
                 f"the raw files are in <a href=\"{REPO}/tree/main/{ECHO_FIXED.as_posix()}\">{ECHO_FIXED.as_posix()}</a>)."),
        Featured("tool-fails-db4908", "The hand-off",
                 "The order system does not answer. The agent offers a person, the caller says yes, and the hand-off record "
                 "carries the confirmed number and the failed lookup, so nobody has to ask again.",
                 "The record above the transcript is what the person taking the call gets: why it was handed off, the number "
                 "the caller confirmed, everything they said, and the lookup that failed. The hand-off is code: a yes to the "
                 "offer of a person hands off before the model is asked. There is no phone line, so no call is bridged; the "
                 "record goes to the desk's back end."),
        Featured(RERUN, "The booking, read back by name and date",
                 "The agent reads back the name and the date, and finds the booking only after the yes. This is the booking "
                 "call run again after a fix that afternoon; in the run itself Whisper misheard the name, and that call is "
                 "in the log too.",
                 "The read-back names the booking (“a booking under Priya Shah on March 12”) and nothing is looked "
                 "up until the caller says yes. This is the booking call run again at 16:27 UTC, after the fix to speaking a "
                 "booking's read-back, with the same engines and model. In the run itself "
                 "(<a href=\"booking-eeda56.html\">booking-eeda56</a>) Whisper misheard the name and the call failed."),
    ]


EXTRA_NOTES = {
    "booking-eeda56": "This is the run's booking call, and it failed. Whisper wrote “a booking and a pre-asshot on March "
                      "12th” for “a booking under Priya Shah on March 12”, so there was no name to read back; "
                      "Haiku 5.5 asked for it rather than guess, and the test caller, with nothing more to say, hung up. "
                      "Nothing was looked up. The booking call was run again at 16:27 UTC "
                      f"(<a href=\"{RERUN}.html\">{RERUN}</a>), when Whisper heard the name, and completed.",
    "interrupt-with-echo-37d4af": "As in the other echo call, the agent's own echo (“support desk.” to Whisper) "
                                  "stopped the greeting, which the test did not then count as a false stop. The caller's "
                                  "real interruption later in the call was caught, and the answer stopped where they cut "
                                  "in. The echo was fixed the next day: see the echo call's note.",
    "backchannel-then-interrupt-90bc43": "Look at the second answer: the caller's “uh-huh”, which Whisper wrote as "
                                         "“Aha!”, paused it, and it resumed, because a backchannel is not an "
                                         "interruption. The caller's later “Never mind” stopped the third answer.",
}


# ---- the recorded data ---------------------------------------------------------------------------------------------
def snapshot(db: str | Path, out: Path = DATA, ids: tuple[str, ...] = LEAD_CALLS + TYPED_CALLS) -> Path:
    """Copy the replayed calls, every stored row of each, out of the call log into replay/data/calls.json."""
    store = Store(db)
    calls = []
    for call_id in ids:
        try:
            calls.append(store.call(call_id))
        except KeyError:
            raise SystemExit(f"replay snapshot: call {call_id} is not in {db}") from None
    out.mkdir(parents=True, exist_ok=True)
    path = out / "calls.json"
    path.write_text(json.dumps({"calls": calls}, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


def load(data: Path = DATA) -> Store:
    """The snapshot, back in a call log in memory, so history.py reads it exactly as the server would."""
    store = Store()
    tables = {"call": "calls", "turns": "turns", "timings": "timings", "tool_calls": "tool_calls", "events": "events"}
    columns = {t: {r[1] for r in store.db.execute(f"pragma table_info({t})")} for t in tables.values()}
    for record in json.loads((data / "calls.json").read_text(encoding="utf-8"))["calls"]:
        for key, table in tables.items():
            rows = [record[key]] if key == "call" else record[key]
            for row in rows:
                if not set(row) <= columns[table]:
                    raise ValueError(f"{data / 'calls.json'}: unknown columns in {table}: {sorted(set(row) - columns[table])}")
                names = list(row)
                store.db.execute(f"insert into {table} ({', '.join(names)}) values ({', '.join('?' * len(names))})",
                                 [row[n] for n in names])
    store.db.commit()
    return store


def results(folder: Path = RESULTS) -> dict[str, dict[str, Any]]:
    """The eight measured configurations of 2026-11-27 and their booking re-runs, by file name."""
    out = {}
    for path in sorted(folder.glob("calls-*.json")):
        run = json.loads(path.read_text(encoding="utf-8"))
        rerun_path = folder / "booking-after-fix" / path.name
        run["rerun"] = json.loads(rerun_path.read_text(encoding="utf-8")) if rerun_path.exists() else None
        out[path.name] = run
    return out


def completed_with_rerun(run: dict[str, Any]) -> int:
    """Calls completed, counting the booking re-run in place of the run's own booking call, as RESULTS.md does."""
    done = run["summary"]["completed"]
    if not run.get("rerun"):
        return done
    booking = next(c for c in run["calls"] if c["call"] == "booking")
    rerun = next(c for c in run["rerun"]["calls"] if c["call"] == "booking")
    return done - int(booking["completed"]) + int(rerun["completed"])


def echo_greetings_cut(runs: dict[str, dict[str, Any]]) -> tuple[int, int]:
    """In the echo calls on the real speech engines: how many had the greeting stopped by the agent's own echo, of how many."""
    echo = [c for name, r in runs.items() if r["settings"]["engines"] == "local"
            for c in r["calls"] if c["call"] in ("echo-on-the-line", "interrupt-with-echo")]
    cut = [c for c in echo if any(i["turn"] == 0 and i["outcome"] == "stopped" for i in c["interruptions"])]
    return len(cut), len(echo)


# ---- recording a typed call ----------------------------------------------------------------------------------------
async def record_typed(lines: list[str], db: str | Path, name: str = "keypad-offer") -> str:
    """A call typed into a real call session, as the console's "Say it by typing" and keypad send it, on the stand-ins:
    the rule-based agent (no model), a loudness detector, typed text and a tone voice. A simulated phone plays the
    agent's audio in real time and acknowledges it, as the browser does. "keypad:4472" keys 4472 in and presses #."""
    from .agent import Agent
    from .audio import FRAME, FRAME_MS, float_to_pcm16
    from .call import CallSession
    from .desk import Desk
    from .harness import Phone
    from .policy import policy_llm
    from .server import standin_engines

    import numpy as np

    store = Store(db)
    phone = Phone()
    session = CallSession(f"{name}-{uuid.uuid4().hex[:6]}", standin_engines(), Agent(policy_llm(), Desk()), phone.receive, store,
                          source="typed call")
    phone.session = session
    silence = float_to_pcm16(np.zeros(FRAME, dtype=np.float32))

    async def line_open(ms: float = 0.0, until_quiet: bool = False) -> None:
        """Keep the line open in real time, silent, playing what the agent says."""
        for _ in range(int(60_000 / FRAME_MS)):
            await phone.tick()
            await session.on_audio(silence)
            await asyncio.sleep(FRAME_MS / 1000)
            ms -= FRAME_MS
            if ms <= 0 and (not until_quiet or (session.state == "idle" and not phone.queue)):
                return

    await session.start()
    await line_open(until_quiet=True)
    for line in lines:
        await line_open(800)  # a moment to read the answer and type
        if line.startswith("keypad:"):
            await session.on_control({"type": "keypad", "digits": line.removeprefix("keypad:")})
        else:
            await session.on_control({"type": "typed", "text": line})
        await line_open(200, until_quiet=True)
    await session.on_control({"type": "hangup"})
    await session.close("caller hung up")
    return session.id


# ---- the pages -----------------------------------------------------------------------------------------------------
def e(text: Any) -> str:
    return html.escape(str(text), quote=True)


def ms(x: float | None) -> str:
    return "—" if x is None else f"{round(x):,}"


def day(iso: str) -> str:
    return datetime.fromisoformat(iso.replace("Z", "+00:00")).astimezone(UTC).strftime("%-d %B %Y")


def data_json(obj: Any) -> str:
    """JSON safe inside <script type="application/json">."""
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")


@dataclass(frozen=True)
class Band:
    what: str  # "Recorded run" / "Measured runs"
    date: str
    model: str  # HTML

    def html(self) -> str:
        return (f'<p class="replay-band" role="note"><b>{e(self.what)}</b>, {e(self.date)}, {self.model}, '
                f'<b>replayed: not live</b>.</p>')


def nav(root: str, current: str, total: int) -> str:
    items = [("home", "index.html", "Replay", ""), ("live", "console.html", "On air", ""),
             ("calls", "calls/index.html", "Call log", f' <span class="mono" id="calls-total">({total})</span>'),
             ("configs", "configurations.html", "Eight configurations", "")]
    links = "".join(f'<a href="{root}{href}" id="nav-{key}"{" aria-current=\"page\"" if key == current else ""}>{e(label)}{extra}</a>'
                    for key, href, label, extra in items)
    return f'<nav class="views" aria-label="Replay">{links}<a class="repo" href="{REPO}">Repository</a></nav>'


def not_live(root: str) -> str:
    return (f'<div class="notice replay-notice" id="notice" role="note"><p id="notice-text">In the replay this is not live: '
            f'the calls below were recorded, and nothing here starts a call or uses the microphone. '
            f'<a href="{REPO}#quick-start">Run it yourself</a> with one command and talk to it; the browser gives a page the '
            f'microphone only over HTTPS or on localhost, so open it at <span class="mono">http://127.0.0.1:8030</span>.</p>'
            f'<div class="notice-actions" id="notice-actions"></div></div>')


def footer(root: str) -> str:
    return (f'<footer class="replay-foot"><p>Voice Desk, by Geetam. <a href="{REPO}">The code</a>, '
            f'<a href="{REPO}/blob/main/RESULTS.md">RESULTS.md</a>, <a href="{REPO}#quick-start">Quick start</a>. '
            f'The test calls, the orders, the booking and the caller in them are invented. The calls were not recorded as '
            f'audio, so the replay has none. Type: Chivo and Chivo Mono, '
            f'<a href="{root}static/fonts/OFL.txt">SIL Open Font License 1.1</a>.</p></footer>')


class Site:
    def __init__(self, data: Path = DATA, results_dir: Path = RESULTS, live: Path | None = None):
        self.live = live_url(live if live is not None else data.parent / "live.json")
        self.store = load(data)
        self.runs = results(results_dir)
        self.lead = self.runs[LEAD_FILE]
        stored = {r["id"] for r in self.store.db.execute("select id from calls")}
        self.lead_ids = [i for i in LEAD_CALLS if i in stored]
        self.typed_ids = [i for i in TYPED_CALLS if i in stored]
        self.ids = self.lead_ids + self.typed_ids
        self.transcripts = {i: transcript(self.store, i) for i in self.ids}
        self.featured = [f for f in _featured(echo_greetings_cut(self.runs)) if f.call in self.transcripts]
        self.notes = {**EXTRA_NOTES, **{f.call: f.note for f in self.featured}}
        self.result_of = {c["call"]: c for c in self.lead["calls"]}
        self.result_of_rerun = {c["call"]: c for c in (self.lead["rerun"] or {"calls": []})["calls"]}
        self.date = day(self.lead["machine"]["measured_at"])
        self.list = [self.list_row(i) for i in self.ids]

    # what the call list shows for each call: history.summary_row of Store.calls, as /api/calls serves it, with the run
    def list_row(self, call_id: str) -> dict[str, Any]:
        if not hasattr(self, "_listed"):
            self._listed = {r["id"]: summary_row(r) for r in self.store.calls()}
        row = dict(self._listed[call_id])
        if call_id == RERUN:
            row["source"] = "test call, run again after the fix"
        elif call_id in self.typed_ids:
            row["source"] = "typed call, stand-ins"
        return row

    def name(self, call_id: str) -> str:
        return call_id.rsplit("-", 1)[0]

    def band_for(self, call_id: str | None = None) -> Band:
        if call_id in self.typed_ids:
            when = day(datetime.fromtimestamp(self.store.call(call_id)["call"]["started"], UTC).isoformat())
            return Band("Recorded run", when, "<b>stand-in model</b> (the rule-based agent, no language model) and the "
                                              "stand-in speech engines, typed")
        return Band("Recorded run", self.date, 'Claude Haiku 5.5 (<span class="mono">claude-haiku-5-5</span>, effort low) on '
                                               "Silero VAD, faster-whisper base.en and Piper")

    def config_for(self, call_id: str) -> dict[str, Any]:
        """What /api/config would have said for the desk that took the call."""
        call = self.store.call(call_id)["call"]
        engines = json.loads(call["engines"])
        standin = call_id in self.typed_ids
        how = ("Typed into the desk for this replay (voice-desk replay record-typed)." if standin else
               "Recorded by voice-desk measure --engines local --llm anthropic:claude-haiku-5-5; the caller is a second Piper "
               "voice, en_GB-alan-medium.")
        return {"version": None,
                "engines": {"mode": "standin" if standin else "local", "standin": standin, "reason": how,
                            "stages": engine_labels(engines)},
                "agent": {"spec": None if standin else call["agent"], "standin": standin,
                          "label": "rule-based stand-in" if standin else "Claude Haiku 5.5 (anthropic:claude-haiku-5-5)",
                          "effort": None if standin else "low", "reason": ""},
                "notes": []}

    # ---- the console's own page, with the recorded calls in it ----
    def console_page(self, root: str, title: str, view: str, open_id: str | None = None, onair: str | None = None,
                     detail: str = "") -> str:
        page = (WEB / "console.html").read_text(encoding="utf-8")
        focus = open_id or onair or self.lead_ids[0]
        replay = {"root": root, "view": view, "open": open_id, "onair": onair, "calls": self.list,
                  "transcripts": {i: self.transcripts[i] for i in (open_id, onair) if i},
                  "config": self.config_for(focus), "note": self.note_html(open_id) if open_id else ""}

        def swap(old: str, new: str) -> None:
            nonlocal page
            if page.count(old) != 1:
                raise ValueError(f"console.html has changed: {old[:60]!r} is not there once")
            page = page.replace(old, new)

        swap("<title>Voice Desk · call console</title>", f"<title>{e(title)} · Voice Desk replay</title>")
        swap('<meta charset="utf-8">', f'<meta charset="utf-8">\n{CSP_META}')
        page = page.replace('href="static/', f'href="{root}static/').replace('src="static/', f'src="{root}static/')
        swap(f'<link rel="stylesheet" href="{root}static/onair.css">',
             f'<link rel="stylesheet" href="{root}static/onair.css">\n<link rel="stylesheet" href="{root}static/replay.css">')
        swap("<body>", f'<body class="replay">\n{self.band_for(open_id or onair).html()}')
        start = page.index('<nav class="views"')
        end = page.index("</nav>", start) + len("</nav>")
        page = page[:start] + nav(root, "calls" if view == "calls" else "live", len(self.list)) + page[end:]
        start = page.index('<fieldset class="byok" id="byok" hidden>')  # a visitor's key is for the live desk only
        page = page[:start] + page[page.index("</fieldset>", start) + len("</fieldset>"):].lstrip(" ")
        start = page.index('<div class="notice" id="notice"')
        end = page.index("</div>\n</div>", start) + len("</div>\n</div>")
        page = page[:start] + not_live(root) + page[end:]
        swap('<button id="start" type="button">Start a call</button>', '<button id="start" type="button" disabled>Start a call</button>')
        swap('<a href="#/calls">call log</a>', f'<a href="{root}calls/index.html">call log</a>')
        if view == "calls":
            swap('<main id="view-live" class="desk">', '<main id="view-live" class="desk" hidden>')
            swap('<section id="view-calls" class="calls-view" aria-labelledby="calls-title" hidden>',
                 f'<section id="view-calls" class="calls-view{" has-open" if open_id else " has-summary"}" aria-labelledby="calls-title">')
            if detail:
                start = page.index('<article id="call-detail"')
                body = page.index(">", start) + 1
                end = page.index("</article>", body)
                page = page[:body] + detail + page[end:]
        swap(f'<script src="{root}static/client.js"></script>',
             f'<script type="application/json" id="replay-data">{data_json(replay)}</script>\n'
             f'<noscript><p class="replay-noscript">The calls are drawn by the console\'s own script: turn JavaScript on to '
             f'read them.</p></noscript>\n<script src="{root}static/client.js"></script>')
        swap("</body>", f"{footer(root)}\n</body>")
        return page

    def note_html(self, call_id: str) -> str:
        note = self.notes.get(call_id)
        about = ABOUT.get(self.name(call_id), "")
        parts = []
        if about:
            what = "The typed call" if call_id in self.typed_ids else "The test call"
            parts.append(f'<p><span class="label">{what}</span> {e(about)}</p>')
        if note:
            parts.append(f"<p>{note}</p>")
        if not parts:
            return ""
        return f'<section class="replay-note" aria-label="About this call">{"".join(parts)}</section>'

    # ---- the call log: the run's summary and every call with its timings ----
    def run_summary(self) -> str:
        s, rerun_done = self.lead["summary"], completed_with_rerun(self.lead)
        cell = lambda label, value, sub="": (f'<div><span class="label">{label}</span><span class="value">{value}</span>'  # noqa: E731
                                             f'{f"<span class=sub>{sub}</span>" if sub else ""}</div>')
        rows = []
        for call_id in self.ids:
            t = self.transcripts[call_id]
            r = (self.result_of_rerun if call_id == RERUN else self.result_of).get(self.name(call_id))
            heard = [row["timings"]["end_of_speech_to_first_audio_heard"] for row in t["rows"]
                     if "end_of_speech_to_first_audio_heard" in row.get("timings", {})]
            cut = [b["pause_ms"] for row in t["rows"] for b in row.get("barge_ins", []) if b["pause_ms"] is not None]
            done = "—" if r is None else "yes" if r["completed"] else "<b>no</b>"
            joined = lambda xs: " ".join(f'<span class="nw">{ms(x)}</span>' for x in xs) or "—"  # noqa: E731
            rows.append(f'<tr><th scope="row"><a href="{e(call_id)}.html" class="mono">{e(call_id)}</a>'
                        f'{" <span class=tag>stand-ins</span>" if call_id in self.typed_ids else ""}'
                        f'{" <span class=tag>re-run</span>" if call_id == RERUN else ""}</th>'
                        f'<td class="about">{e(ABOUT.get(self.name(call_id), ""))}</td>'
                        f'<td>{joined(heard)}</td><td>{joined(cut)}</td><td>{done}</td></tr>')
        return (
            '<h2 class="detail-title">The run replayed here</h2>'
            '<div class="detail-head">'
            + cell("Recorded", e(self.date), "on the Linux server, alone on the machine")
            + cell("Agent", "Claude Haiku 5.5", "claude-haiku-5-5, effort low")
            + cell("Speech", "Silero, Whisper, Piper", "faster-whisper base.en on the CPU")
            + cell("First audio", f'<span class="mono">{ms(s["ttfa_ms"]["median"])} ms</span>',
                   f'median of {s["turns_timed"]} answers · p95 {ms(s["ttfa_ms"]["p95"])} ms')
            + cell("Interruption to silence", f'<span class="mono">{ms(s["interrupt_to_silence_ms"]["median"])} ms</span>',
                   f'median of {s["interrupt_to_silence_ms"]["n"]} · max {ms(s["interrupt_to_silence_ms"]["max"])} ms')
            + cell("Completed", f'{s["completed"]} of {s["calls"]}', f'{rerun_done} of {s["calls"]} with the booking re-run')
            + "</div>"
            f'<p class="replay-prose">Twenty scripted calls, each spoken into a real call session in real time by a second '
            f'Piper voice, with noise, echo, coughs and interruptions where the call says so; the speech is synthetic, the '
            f'engines and the model are real. Wrong numbers acted on: {s["wrong_numbers_acted_on"]}. Missed interruptions: '
            f'{s["missed_barge_ins"]}. False cut-offs: {s["false_cutoffs"]}. The run\'s summary is timed by the test caller '
            f'at its own ear; the figures per answer below, and on each call\'s page, are the server\'s record of the same '
            f'answers, so they differ by a few tens of milliseconds. All eight configurations are on '
            f'<a href="../configurations.html">their own page</a>.</p>'
            f'<h3 class="stage-title">Every call, with its timings (ms)</h3>'
            f'<div class="table-wrap"><table class="stages calls-table"><thead><tr><th scope="col">Call</th>'
            f'<th scope="col">What happens</th><th scope="col">First audio heard, per answer</th>'
            f'<th scope="col">Caller cut in, to the pause</th><th scope="col">Completed</th></tr></thead>'
            f'<tbody>{"".join(rows)}</tbody></table></div>')

    # ---- the landing page ----
    def index_page(self) -> str:
        s = self.lead["summary"]
        rerun_done = completed_with_rerun(self.lead)
        featured = "".join(
            f'<li class="row agent"><span class="t mono">{n:02d}</span><span class="who">{e(f.title)}</span>'
            f'<span class="what"><a href="calls/{e(f.call)}.html">{e(f.call)}</a>'
            f'{" <span class=tag>stand-ins</span>" if f.call in self.typed_ids else ""}<br>{e(f.line)}</span></li>'
            for n, f in enumerate(self.featured, 1))
        pages = (
            f'<li class="row"><span class="t mono">all</span><span class="who">Call log</span><span class="what">'
            f'<a href="calls/index.html">Every call of the run</a>, {len(self.lead_ids)} with the booking re-run, each with the '
            f'time every stage took, and each on its own page.</span></li>'
            f'<li class="row"><span class="t mono">desk</span><span class="who">On air</span><span class="what">'
            f'<a href="console.html">The console</a> as it stood when the corrected read-back call ended, with the microphone '
            f'off.</span></li>'
            f'<li class="row"><span class="t mono">8</span><span class="who">Measured</span><span class="what">'
            f'<a href="configurations.html">The eight configurations</a> of {e(self.date)}: stand-in and real speech '
            f'engines, the rule-based agent, Haiku 5.5 and Opus 5.5.</span></li>')
        body = f"""
<header class="desk-head">
  <div class="call-id"><span class="label">Replay of</span> <span class="mono">Voice Desk</span></div>
  <div class="line"><span class="label">Line</span> <span>recorded, {e(self.date)}</span></div>
  <div class="lamp-cell"><div class="lamp" role="img" aria-label="on air lamp, off: nothing is live">On air</div></div>
  <div class="readout"><span class="label">End of speech to first audio</span>
    <span class="big mono">{ms(s["ttfa_ms"]["median"])} ms</span><span class="sub mono">median of {s["turns_timed"]} · p95 {ms(s["ttfa_ms"]["p95"])} ms</span></div>
  <div class="readout"><span class="label">Interruption to silence</span>
    <span class="big mono">{ms(s["interrupt_to_silence_ms"]["median"])} ms</span><span class="sub mono">median of {s["interrupt_to_silence_ms"]["n"]} · none missed</span></div>
  <div class="actions">{self.live_button()}<a class="button" href="#run">Run it yourself</a></div>
</header>
{nav("", "home", len(self.list))}
<main class="desk replay-home">
  <section class="strips" aria-label="About Voice Desk">
    <section class="setup">
      <h1>Voice Desk</h1>
      <p>A phone-style voice agent for a shop's customer desk, every stage its own code. The caller talks; the agent
      transcribes them as they speak, decides when they have finished, reads any order number back before it looks it
      up, answers sentence by sentence in speech, and stops the moment the caller talks over it, remembering only the part
      they heard. Asking for a person hands the call off with a record, so nobody asks again.</p>
    </section>
    {self.live_strip()}
    <div class="strip" data-stage="stt">
      <h2>The problem</h2>
      <p>People phoning a support line that an AI answers mostly complain that it mishears them, that it is hard to get
      past it to a person, and that once they reach one they start again: 83% still repeat themselves after a transfer
      (<a href="https://www.five9.com/news/news-releases/new-five9-research-ai-adoption-cx-hits-92-consumer-trust-still-depends-human">Five9, 2026-06</a>).
      <a href="{REPO}#the-problem">The problem, with the evidence</a>.</p>
    </div>
    <div class="strip" data-stage="agent">
      <h2>Measured, {e(self.date)}</h2>
      <p>With Claude Haiku 5.5 on the real speech engines, over the twenty test calls: first audio
      <b class="mono">{ms(s["ttfa_ms"]["median"])} ms</b> after the caller stopped (median; p95 {ms(s["ttfa_ms"]["p95"])} ms),
      interruptions silenced in <b class="mono">{ms(s["interrupt_to_silence_ms"]["median"])} ms</b> (median of
      {s["interrupt_to_silence_ms"]["n"]}, none missed), {s["wrong_numbers_acted_on"]} wrong numbers acted on, and
      {s["completed"]} of {s["calls"]} calls completed ({rerun_done} with the booking call run again after a fix). The speech
      is synthetic and there is no network or phone line in these. <a href="{REPO}/blob/main/RESULTS.md#run-3-the-linux-server-alone-on-the-machine-with-real-models-2026-11-27">RESULTS.md</a>
      has every number, with its machine.</p>
    </div>
  </section>
  <section class="log" aria-labelledby="replays-title">
    <h2 id="replays-title" class="log-title">See a recorded run</h2>
    <div class="log-head"><span>No.</span><span>What</span><span>The call</span></div>
    <ol class="replay-list">{featured}</ol>
    <div class="log-head"><span></span><span>Pages</span><span></span></div>
    <ol class="replay-list">{pages}</ol>
    <p class="hint">Every page is a recorded run, replayed: the calls of {e(self.date)} come from the test caller, with the
    engines and the model named on each. The calls were not recorded as audio, so the replay has none.</p>
    <div class="strip" data-stage="tts" id="run">
      <h2>Run it yourself</h2>
      <div class="well"><pre class="well-text mono">git clone {REPO}
cd voice-desk
docker compose up --build</pre></div>
      <p>Then open <span class="mono">http://127.0.0.1:8030</span> and press <b>Start a call</b>. No key is needed: the
      rule-based stand-in answers until <span class="mono">ANTHROPIC_API_KEY</span> is set. The browser gives a page the
      microphone only over HTTPS or on localhost; on a remote machine, forward the port with
      <span class="mono">ssh -L 8030:127.0.0.1:8030 you@host</span>. <a href="{REPO}#quick-start">Quick start</a>.</p>
    </div>
    {self.own_tool_strip()}
  </section>
</main>"""
        band = Band("Recorded runs", self.date, "Claude Haiku 5.5 (and one typed call on the stand-in model, 28 November)")
        return self.shell("", "Voice Desk: recorded calls, replayed", band, body)

    # ---- "Use it with your own AI tool": the model and the tools a visitor already has, on a desk they run ----
    def own_tool_strip(self) -> str:
        config = json.dumps({"instructions": "You also keep the showroom's calendar.",
                             "mcpServers": {"calendar": {"command": "uvx", "args": ["your-calendar-mcp"],
                                                         "env": {"CALENDAR_TOKEN": "${CALENDAR_TOKEN}"}}}}, indent=2)
        return f"""<div class="strip" data-stage="agent" id="own-tool">
      <h2>Use it with your own AI tool</h2>
      <p>On a desk you run yourself (the live desk offers neither), the agent can use the tools and the model you already
      have.</p>
      <h3>Your MCP tools, behind a voice that asks first</h3>
      <p>Point the desk at any MCP server (a calendar, a CRM) and its tools become the agent's. A tool the server does
      not mark read-only is read back to the caller and runs only after their yes, once; the agent may not say it is
      done unless the tool said so; and what a tool returns is passed to the model as data, not instructions.</p>
      <div class="well"><pre class="well-text mono">uv sync --extra mcp
VOICE_DESK_LLM=anthropic:claude-haiku-5-5 ANTHROPIC_API_KEY=... \\
  uv run voice-desk serve --mcp-config mcp.json</pre></div>
      <div class="well"><pre class="well-text mono">{e(config)}</pre></div>
      <p><a href="{REPO}#use-it-with-your-own-ai-tool">The fields, and what each check does</a>.</p>
      <h3>A local model, no API cost</h3>
      <p>The agent can be a model on your own machine (Ollama, LM Studio, llama.cpp, vLLM): no key, nothing billed, and
      with the local speech engines the whole desk runs offline. The read-back, the claim check and the hand-off are
      code, so they hold whichever model answers. Its time to first audio is not measured yet, and a small CPU is the
      wrong place for it: <a href="{REPO}#a-local-model-no-api-cost">its limits</a>.</p>
      <div class="well"><pre class="well-text mono">ollama pull qwen3:8b
VOICE_DESK_LLM=local:qwen3:8b uv run voice-desk serve</pre></div>
    </div>"""

    # ---- "Try it live": first on the landing page ----
    def live_button(self) -> str:
        if self.live:
            return f'<a class="button live-link" href="{e(self.live)}">Try it live</a>'
        return '<a class="button live-link" href="#run">Live version: being deployed</a>'

    def live_strip(self) -> str:
        what = ("Talk to the desk from your browser: allow the microphone, or type. Ask where an order is (try 4471), "
                "answer the read-back, talk over the answer, ask for a person. Book a chair fitting, then ask to move it, which "
                "no tool there can do, and watch the claim that it is done blocked. With no key the rule-based stand-in answers, on "
                "the real speech engines (Silero VAD, faster-whisper base.en, Piper); with your own Anthropic key, Claude Haiku "
                "5.5, Sonnet 5.5 or Opus 5.5, with the cost shown. One caller at a time, three minutes a call, and nothing "
                "you say is kept.")
        if self.live:
            body = f'<p>{e(what)}</p><p><a class="button live-link" href="{e(self.live)}">Try it live</a></p>'
        else:
            body = (f'<p><b>Live version: being deployed.</b> Until it is, <a href="#run">run it yourself</a>: one command, '
                    f'no key. Once it is up, this is where to try it. {e(what)}</p>')
        return f'<div class="strip live-strip" data-stage="vad" id="live"><h2>Try it live</h2>{body}</div>'

    # ---- the eight configurations ----
    def configurations_page(self) -> str:
        order = ["calls-standin-silence-text-400ms.json", "calls-standin-silence-text-anthropic-claude-haiku-5-5-effort-low.json",
                 "calls-standin-silence-text-anthropic-claude-opus-5-5-effort-low.json",
                 "calls-standin-silence-text-anthropic-claude-opus-5-5.json", "calls-local-silence-text-400ms.json",
                 "calls-local-smart-turn-400ms.json", "calls-local-silence-400ms.json", LEAD_FILE]
        turn = {"silence+text": "silence + text", "smart-turn": "Smart Turn v3", "silence": "silence only"}
        rows = []
        for name in [n for n in order if n in self.runs] + [n for n in self.runs if n not in order]:
            r = self.runs[name]
            st, s = r["settings"], r["summary"]
            engines = "stand-in" if st["engines"] == "standin" else "Silero, Whisper base.en, Piper"
            if st["llm"]:
                model = {"anthropic:claude-haiku-5-5": "Claude Haiku 5.5", "anthropic:claude-opus-5-5": "Claude Opus 5.5"}.get(
                    st["llm"], st["llm"])
                agent = f'{model}, {"effort " + st["effort"] if st["effort"] else "its default effort"}'
            else:
                agent = f'rule-based, {round(st["model_delay_s"] * 1000)} ms'
            lead = name == LEAD_FILE
            first, text, cut = s["ttfa_ms"], s["llm_first_text_ms"], s["interrupt_to_silence_ms"]
            rows.append(
                f'<tr{" class=lead" if lead else ""}><th scope="row">{e(engines)}<br><span class="sub">{e(turn.get(st["turn"], st["turn"]))}'
                f'</span></th><td class="left">{e(agent)}{"<br><a href=calls/index.html>the run replayed here</a>" if lead else ""}</td>'
                f'<td>{ms(first["median"])} / {ms(first["p95"])}</td><td>{ms(text["median"])} / {ms(text["p95"])}</td>'
                f'<td>{ms(cut["median"])} ({cut["n"]})</td><td>{s["completed"]} of {s["calls"]}</td>'
                f'<td>{completed_with_rerun(r)} of {s["calls"]}</td><td>{s["false_cutoffs"]}</td><td>{s["numbers_misheard"]}</td>'
                f'<td>{s["wrong_numbers_acted_on"]}</td>'
                f'<td><a href="{REPO}/blob/main/{RESULTS.as_posix()}/{e(name)}" aria-label="the result file of this run">JSON</a></td></tr>')
        m = self.lead["machine"]
        packages = ", ".join(f"{k} {v}" for k, v in m["packages"].items() if v and k != "voice-desk")
        cut, of = echo_greetings_cut(self.runs)
        body = f"""
{nav("", "configs", len(self.list))}
<main class="replay-page">
  <h1>The twenty test calls in eight configurations</h1>
  <p class="replay-prose">Measured on {e(self.date)}, one configuration after another with nothing else running on the
  machine: {e(m["cpu"])}, {m["logical_cpus"]} logical CPUs, no GPU, {e(m["os"].split(" (")[0])}, Python {e(m["python"])}, {e(packages)}.
  Every figure below is read from the result files in <a href="{REPO}/tree/main/{RESULTS.as_posix()}">{e(RESULTS.as_posix())}</a>;
  times are in milliseconds, taken at the test caller's ear. Voice-desk's model calls that day, priced by a local proxy,
  cost $0.33 in all.</p>
  <div class="table-wrap"><table class="stages configs">
    <thead><tr><th scope="col">Speech engines, end of turn</th><th scope="col">Agent</th>
    <th scope="col">First audio after the caller stops, median / p95</th><th scope="col">Model's first text, median / p95</th>
    <th scope="col">Interruption to silence, median (n)</th><th scope="col">Completed in the run</th>
    <th scope="col">With the booking re-run</th><th scope="col">False cut-offs</th><th scope="col">Numbers misheard</th>
    <th scope="col">Wrong numbers acted on</th><th scope="col">Raw</th></tr></thead>
    <tbody>{"".join(rows)}</tbody></table></div>
  <section class="replay-prose">
    <h2 class="stage-title">How to read it</h2>
    <ul>
      <li><b>Completed</b> means the right order was looked up and its status spoken, the right answer given, or the call
      handed to a person when that was expected. A transfer that was not expected counts as not completed: Opus 5.5 at low
      effort handed the caller who asked to move a delivery to a person, which the desk cannot do.</li>
      <li><b>The booking re-run.</b> The booking call failed in every run. On the stand-in engines, and with Smart Turn, a
      bug introduced earlier that day stopped a booking's read-back being spoken; in the other three runs on the real engines
      Whisper misheard the name first. After the fix the booking call was run again alone in each configuration
      (<a href="{REPO}/tree/main/{RESULTS.as_posix()}/booking-after-fix">booking-after-fix</a>); on the real engines
      Whisper heard the name in two of the four. The second completed column counts that re-run in place of the run's
      own booking call.</li>
      <li><b>Numbers misheard</b> is 2 in each stand-in run because the scripted recogniser mishears on purpose in two calls;
      every one was read back and corrected before a lookup, so none was acted on.</li>
      <li><b>The echo.</b> No configuration had a false stop as the test counted them then (after a cough or a backchannel),
      but on the real speech engines the agent's own echo stopped its greeting in {cut} of the {of} echo calls, which the
      test did not count. The next day the cause was found and fixed, and the test now counts any stop no interruption
      caused (<a href="{REPO}/blob/main/RESULTS.md#{ECHO_FIXED_ANCHOR}">RESULTS.md</a>).</li>
      <li>The speech is synthetic (a Piper voice is the caller), there is no network or phone line, and Smart Turn was
      measured on speech it was not trained on. <a href="{REPO}/blob/main/RESULTS.md">RESULTS.md</a> says what each run
      shows, and what is not measured yet.</li>
    </ul>
  </section>
</main>"""
        band = Band("Measured runs", self.date, "the rule-based stand-in model, Claude Haiku 5.5 and Claude Opus 5.5")
        return self.shell("", "Eight configurations", band, body)

    def shell(self, root: str, title: str, band: Band, body: str) -> str:
        return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
{CSP_META}
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{e(title)} · Voice Desk replay</title>
<meta name="description" content="Recorded calls of Voice Desk, a voice agent for a shop's support desk, replayed: transcripts, read-backs, interruptions and the time every stage took.">
<link rel="icon" href="{root}static/favicon.svg" type="image/svg+xml">
<link rel="preload" href="{root}static/fonts/chivo-latin.woff2" as="font" type="font/woff2" crossorigin>
<link rel="stylesheet" href="{root}static/onair.css">
<link rel="stylesheet" href="{root}static/replay.css">
</head>
<body class="replay">
{band.html()}{body}
{footer(root)}
</body>
</html>
"""

    def write(self, out: Path) -> list[Path]:
        if out.exists():
            shutil.rmtree(out)
        static = out / "static"
        (static / "fonts").mkdir(parents=True)
        for name in ("onair.css", "replay.css", "client.js", "favicon.svg"):
            shutil.copy2(WEB / name, static / name)
        for font in (WEB / "fonts").iterdir():
            shutil.copy2(font, static / "fonts" / font.name)
        (out / ".nojekyll").write_text("", encoding="utf-8")
        pages = {
            out / "index.html": self.index_page(),
            out / "configurations.html": self.configurations_page(),
            out / "console.html": self.console_page("", "On air", "live", onair=ONAIR if ONAIR in self.transcripts else self.lead_ids[0]),
            out / "calls" / "index.html": self.console_page("../", "Call log", "calls", detail=self.run_summary()),
        }
        for call_id in self.ids:
            pages[out / "calls" / f"{call_id}.html"] = self.console_page("../", f"Call {call_id}", "calls", open_id=call_id)
        for path, text in pages.items():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
        return list(pages)


def build(out: Path, data: Path = DATA, results_dir: Path = RESULTS, live: Path | None = None) -> list[Path]:
    return Site(data, results_dir, live).write(out)
