"""The replay pages: the recorded calls as a static site, built from the data committed in replay/data.

The site is served by GitHub Pages under /voice-desk/, not at the root, and has no server behind it, so every link
and asset must be relative and must resolve inside the built folder, and every page must say it is a replay.
"""

from __future__ import annotations

import asyncio
import html
import json
import re
from html.parser import HTMLParser
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from voice_desk import replay
from voice_desk.server import app, default_agent, standin_engines
from voice_desk.store import Store

ROOT = Path(__file__).resolve().parents[1]
DATA, RESULTS = ROOT / "replay" / "data", ROOT / "results" / "2026-11-27-server"


@pytest.fixture(scope="module")
def site(tmp_path_factory) -> Path:
    out = tmp_path_factory.mktemp("site") / "_site"
    replay.build(out, DATA, RESULTS)
    return out


class Refs(HTMLParser):
    """Every href and src on a page, and the replay data written into it."""

    def __init__(self):
        super().__init__()
        self.refs: list[str] = []
        self.band: str | None = None
        self.first_tag: str | None = None
        self._in, self._data, self.data = None, [], None

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if self.first_tag is None and tag not in ("html", "head", "meta", "title", "link", "body"):
            self.first_tag = f"{tag}.{a.get('class', '')}"
        self.refs += [a[k] for k in ("href", "src") if a.get(k)]
        if tag == "p" and "replay-band" in (a.get("class") or ""):
            self._in = "band"
        if tag == "script" and a.get("id") == "replay-data":
            self._in = "data"

    def handle_data(self, data):
        if self._in:
            self._data.append(data)

    def handle_endtag(self, tag):
        if self._in == "band" and tag == "p":
            self.band, self._in, self._data = "".join(self._data), None, []
        elif self._in == "data" and tag == "script":
            self.data, self._in, self._data = json.loads("".join(self._data)), None, []


def parse(path: Path) -> Refs:
    r = Refs()
    r.feed(path.read_text(encoding="utf-8"))
    return r


def local(ref: str) -> bool:
    return not re.match(r"^(?:[a-z][a-z0-9+.-]*:|#)", ref)


def resolves(page: Path, ref: str, site: Path) -> bool:
    target = (page.parent / ref.split("#")[0].split("?")[0]).resolve()
    return target.is_relative_to(site.resolve()) and target.is_file()


def test_the_replay_builds_from_the_committed_data(site):
    calls = json.loads((DATA / "calls.json").read_text(encoding="utf-8"))["calls"]
    ids = [c["call"]["id"] for c in calls]
    assert ids[: len(replay.LEAD_CALLS)] == list(replay.LEAD_CALLS) and ids[len(replay.LEAD_CALLS):] == list(replay.TYPED_CALLS)
    for page in ("index.html", "console.html", "configurations.html", "calls/index.html", *[f"calls/{i}.html" for i in ids]):
        assert (site / page).is_file(), page
    assert sum(f.stat().st_size for f in DATA.rglob("*") if f.is_file()) < 2_000_000  # the recorded data stays small


def test_every_internal_link_and_asset_resolves(site):
    pages = sorted(site.rglob("*.html"))
    assert len(pages) >= 26
    for page in pages:
        r = parse(page)
        for ref in filter(local, r.refs):
            assert resolves(page, ref, site), f"{page.relative_to(site)}: {ref}"
        if r.data:  # what client.js links to: each listed call's page, and the links in the note above a call
            for c in r.data["calls"]:
                assert resolves(page, f"{r.data['root']}calls/{c['id']}.html", site), c["id"]
            for ref in re.findall(r'href="([^"]+)"', r.data.get("note") or ""):
                assert not local(ref) or resolves(page, ref, site), f"{page.relative_to(site)} note: {ref}"
    for css in site.rglob("*.css"):
        for ref in re.findall(r"url\(([^)]+)\)", css.read_text(encoding="utf-8")):
            assert resolves(css, ref.strip("\"'"), site), f"{css.name}: {ref}"


def test_no_page_references_an_absolute_path(site):
    for path in [*site.rglob("*.html"), *site.rglob("*.css")]:
        text = path.read_text(encoding="utf-8")
        refs = parse(path).refs if path.suffix == ".html" else []
        refs += re.findall(r"url\(([^)]+)\)", text)
        assert not [r for r in refs if r.strip("\"'").startswith("/")], path.name
        assert "fonts.googleapis.com" not in text and "fonts.gstatic.com" not in text  # the type is served by the site


def test_each_page_carries_the_label_band(site):
    for page in site.rglob("*.html"):
        r = parse(page)
        assert r.first_tag == "p.replay-band", page.name  # the first thing on the page
        assert r.band and "replayed: not live" in r.band and re.search(r"\d{1,2} \w+ 2026", r.band), page.name
    lead = parse(site / "calls" / f"{replay.LEAD_CALLS[0]}.html").band
    typed = parse(site / "calls" / f"{replay.TYPED_CALLS[0]}.html").band
    assert "Claude Haiku 5.5" in lead and "stand-in" not in lead
    assert "stand-in model" in typed and "Haiku" not in typed  # a stand-in run is never shown as a model's


def test_a_replayed_call_is_what_the_api_serves(site):
    store = replay.load(DATA)
    api = TestClient(app(standin_engines, default_agent(None), store))
    for call_id in ("interrupt-late-de6440", replay.RERUN, replay.TYPED_CALLS[0]):
        written = parse(site / "calls" / f"{call_id}.html").data
        assert written["open"] == call_id and written["view"] == "calls"
        assert written["transcripts"][call_id] == api.get(f"/api/calls/{call_id}/transcript").json()
    listed = {c["id"]: c for c in api.get("/api/calls?limit=1000").json()}
    for c in parse(site / "calls" / "index.html").data["calls"]:
        assert {k: v for k, v in c.items() if k != "source"} == {k: v for k, v in listed[c["id"]].items() if k != "source"}
    onair = parse(site / "console.html").data
    assert onair["view"] == "live" and onair["onair"] == replay.ONAIR and onair["config"]["agent"]["effort"] == "low"


def test_nothing_on_the_console_page_can_start_a_call(site):
    page = (site / "console.html").read_text(encoding="utf-8")
    assert '<button id="start" type="button" disabled>' in page and '<button id="hangup" type="button" disabled>' in page
    assert "In the replay this is not live" in page and "#quick-start" in page and "localhost" in page


def test_the_measured_table_is_read_from_the_result_files(site):
    runs = replay.results(RESULTS)
    assert len(runs) == 8
    # Calls completed, counting the booking re-run in place of the run's own booking call: RESULTS.md's Run 3 column.
    expected = {"calls-standin-silence-text-400ms.json": 20, "calls-standin-silence-text-anthropic-claude-haiku-5-5-effort-low.json": 20,
                "calls-standin-silence-text-anthropic-claude-opus-5-5-effort-low.json": 19,
                "calls-standin-silence-text-anthropic-claude-opus-5-5.json": 20, "calls-local-silence-text-400ms.json": 19,
                "calls-local-smart-turn-400ms.json": 19, "calls-local-silence-400ms.json": 20, replay.LEAD_FILE: 20}
    assert {name: replay.completed_with_rerun(r) for name, r in runs.items()} == expected
    assert replay.echo_greetings_cut(runs) == (7, 8)  # the echo stopped the greeting, which the test did not count then
    page = (site / "configurations.html").read_text(encoding="utf-8")
    for r in runs.values():
        first = r["summary"]["ttfa_ms"]
        assert f"{replay.ms(first['median'])} / {replay.ms(first['p95'])}" in page
    lead = runs[replay.LEAD_FILE]["summary"]
    assert f"{replay.ms(lead['ttfa_ms']['median'])} ms" in (site / "index.html").read_text(encoding="utf-8")


def test_the_page_texts_still_match_the_data():
    """The notes say what the recorded calls show; if the data changes, they must be read again."""
    site = replay.Site(DATA, RESULTS)
    rows = {i: site.transcripts[i]["rows"] for i in site.ids}
    greeting = rows["echo-on-the-line-0a8676"][0]
    assert greeting["interrupted"] and greeting["barge_ins"][0]["words"] == "report desk." and greeting["heard"].endswith("support des")
    assert any(r.get("disclosed_again") for r in rows["echo-on-the-line-0a8676"])
    assert "pre-asshot" in rows["booking-eeda56"][1]["text"] and not site.result_of["booking"]["completed"]
    assert any(x["shown"] == "Priya Shah, March 12" for r in rows[replay.RERUN] for x in r["readback"])
    assert site.transcripts["tool-fails-db4908"]["summary"]["handoff"]["confirmed"][0]["value"] == "4472"
    typed = rows[replay.TYPED_CALLS[0]]
    assert any(r.get("offered_keypad") for r in typed) and any(r.get("keyed") for r in typed)
    reruns = replay.results(RESULTS)
    local_reruns = [r["rerun"]["calls"][0]["completed"] for r in reruns.values() if r["settings"]["engines"] == "local"]
    assert sum(local_reruns) == 2 and len(local_reruns) == 4  # "Whisper heard the name in two of the four"


def test_the_echo_call_says_it_was_fixed_afterwards_and_where_the_evidence_is(site):
    """The echo call is the recording of 2026-11-27 and stays as recorded; its note says the echo was fixed the next
    day, and links to the RESULTS.md block and the raw files that show it."""
    page = (site / "calls" / "echo-on-the-line-0a8676.html").read_text(encoding="utf-8")
    assert "Fixed afterwards" in page and "the echo stopped the greeting in 7 of the 8 echo calls" in page
    assert f"RESULTS.md#{replay.ECHO_FIXED_ANCHOR}" in page and f"tree/main/{replay.ECHO_FIXED.as_posix()}" in page
    headings = re.findall(r"^## (.+)$", (ROOT / "RESULTS.md").read_text(encoding="utf-8"), re.M)
    slugs = {re.sub(r"[^\w\- ]", "", h.lower()).replace(" ", "-") for h in headings}  # GitHub's heading anchors
    assert replay.ECHO_FIXED_ANCHOR in slugs
    assert (ROOT / replay.ECHO_FIXED / "after" / "calls-local-silence-text-400ms.json").is_file()


def test_no_page_says_the_echo_still_goes_uncounted(site):
    """Since 2026-11-28 the test calls count the agent's own echo as a false stop, so the notes recorded the day before
    say the test did not count it then, and the other echo call and the configurations page point to the fix too."""
    pages = {p.relative_to(site).as_posix(): p.read_text(encoding="utf-8") for p in site.rglob("*.html")}
    assert not [name for name, text in pages.items() if "does not count" in text]
    assert "The echo was fixed the next day" in pages["calls/interrupt-with-echo-37d4af.html"]
    assert f"RESULTS.md#{replay.ECHO_FIXED_ANCHOR}" in pages["configurations.html"]


def test_the_recorded_data_holds_no_keys_and_only_invented_calls():
    text = (DATA / "calls.json").read_text(encoding="utf-8")
    assert not re.search(r"sk-ant-|sk-[A-Za-z0-9]{20,}|AIza[0-9A-Za-z_-]{20,}|_API_KEY\s*=|Bearer\s", text)
    calls = json.loads(text)["calls"]
    assert {c["call"]["source"] for c in calls} <= {"test call", "typed call"}
    names = set(re.findall(r"under ([A-Z][a-z]+ [A-Z][a-z]+)", text))
    assert names <= {"Priya Shah"}  # the desk's own made-up booking


def test_a_snapshot_reads_back_as_it_was_stored(tmp_path):
    store = Store(tmp_path / "calls.db")
    store.start_call("snap-0a1b2c", {"vad": "energy", "asr": "scripted", "tts": "tone"}, agent="scripted:desk-policy", source="test call")
    store.turn("snap-0a1b2c", 1, caller_text="Where is order 4471?", agent_text="Just to check, that's order four four seven one.",
               readback=[{"value": "4471", "outcome": "read back"}])
    store.timing("snap-0a1b2c", 1, "end_of_speech_to_first_audio_heard", 990.0)
    store.event("snap-0a1b2c", 10.0, "caller_turn", {"text": "Where is order 4471?"}, turn=1)
    store.end_call("snap-0a1b2c", "caller hung up")
    replay.snapshot(tmp_path / "calls.db", tmp_path / "data", ("snap-0a1b2c",))
    assert replay.load(tmp_path / "data").call("snap-0a1b2c") == store.call("snap-0a1b2c")
    with pytest.raises(SystemExit):
        replay.snapshot(tmp_path / "calls.db", tmp_path / "data", ("no-such-call",))


def test_a_typed_call_is_recorded_with_the_keypad_offer(tmp_path):
    call_id = asyncio.run(replay.record_typed(["Where is order 4471?", "No.", "keypad:4472"], tmp_path / "calls.db"))
    rows = replay.transcript(Store(tmp_path / "calls.db"), call_id)["rows"]
    agent = [r for r in rows if r["who"] == "agent"]
    assert any(r["offered_keypad"] for r in agent)
    keyed = next(r for r in rows if r["who"] == "caller" and r["keyed"])
    assert keyed["text"] == "4472" and keyed["readback"][0]["outcome"] == "keyed"
    assert any(t["tool"] == "lookup_order" and t["status"] == "ok" and t["arguments"]["order_id"] == "4472" for r in agent for t in r["tools"])


def test_the_front_door_puts_try_it_live_first_in_both_states(tmp_path):
    """replay/live.json holds the hosted desk's address, {"url": ""} until it is deployed. Empty, the first button says the
    live version is being deployed and points to "Run it yourself"; set, it is "Try it live", to that address."""
    for url, label, href in (("", "Live version: being deployed", "#run"),
                             ("https://voice-desk.example.org/", "Try it live", "https://voice-desk.example.org/")):
        live = tmp_path / f"live-{bool(url)}.json"
        live.write_text(json.dumps({"url": url}), encoding="utf-8")
        out = tmp_path / f"site-{bool(url)}"
        replay.build(out, DATA, RESULTS, live)
        page = (out / "index.html").read_text(encoding="utf-8")
        first = re.search(r'<a class="button live-link" href="([^"]+)">([^<]+)</a>', page)
        assert (first.group(1), first.group(2)) == (href, label)
        assert page.index("live-link") < page.index('href="#run">Run it yourself')  # first in the header
        assert page.index('id="live"') < page.index('id="replays-title"') < page.index('id="run"')  # live, recorded, yourself
        assert "See a recorded run" in page and "replayed: not live" in page  # the landing page is still the replay's
    live.write_text(json.dumps({"url": "http://voice-desk.example.org/"}), encoding="utf-8")
    with pytest.raises(ValueError):
        replay.build(tmp_path / "site-http", DATA, RESULTS, live)
    committed = json.loads((ROOT / "replay" / "live.json").read_text(encoding="utf-8"))
    assert set(committed) == {"url"} and (committed["url"] == "" or committed["url"].startswith("https://"))


def test_the_front_door_says_how_to_use_it_with_your_own_ai_tool(site):
    """After "Run it yourself": the MCP tools a visitor already has, with the command and a config that parses, and a
    link to the README's section. The hosted desk offers none of it, and the page says so."""
    page = (site / "index.html").read_text(encoding="utf-8")
    assert page.index('id="run"') < page.index('id="own-tool"')
    section = page[page.index('id="own-tool"'):]
    section = section[:section.index("</div>\n  </section>")]
    assert "Use it with your own AI tool" in section and "the live desk offers neither" in section
    assert "--mcp-config mcp.json" in section and "uv sync --extra mcp" in section
    config = re.search(r'<pre class="well-text mono">(\{.*?\})</pre>', section, re.S)
    assert config and "mcpServers" in json.loads(html.unescape(config.group(1)))
    assert "#use-it-with-your-own-ai-tool" in section
    assert "A local model, no API cost" in section and "VOICE_DESK_LLM=local:" in section and "not measured yet" in section


def test_every_page_carries_a_content_security_policy(site):
    for page in site.rglob("*.html"):
        text = page.read_text(encoding="utf-8")
        assert '<meta http-equiv="Content-Security-Policy" content="default-src \'self\'; script-src \'self\';' in text, page.name
        assert not re.search(r'<script[^>]+src="(?:https?:)?//', text), page.name  # no third-party script
