// The call console: the browser is the phone. It sends microphone frames, plays the agent's audio,
// tells the server what has been played, and shows every stage as it happens.
(() => {
  "use strict";
  const $ = (id) => document.getElementById(id);
  const reduced = matchMedia("(prefers-reduced-motion: reduce)").matches;
  let ws = null, ctx = null, mic = null, node = null, analyser = null;
  // The line is the caller's only once the socket is open AND the desk has said "call". Until then nothing typed, keyed or
  // spoken can be sent (a socket that is still connecting cannot send), so none of it is accepted: the controls stay off,
  // the page says "connecting…", and a connection that fails or never answers says so. Microphone audio is not queued
  // either: it is real time, the greeting (with any recording notice) comes first, and the hosted desk refuses audio ahead of the clock.
  let answered = false, micOn = null, connectTimer = null;
  const CONNECT_TIMEOUT_MS = 15000;
  let scheduled = [];   // {id, rate, samples, buffer, source, start, offset, playingSent, done}
  let paused = false, nextTime = 0, t0 = 0;
  const ttfa = [], its = [];
  let currentAgentRow = null, lastBargeAt = null;

  const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
  const clock = () => (((performance.now() - t0) / 1000) | 0);
  const mmss = () => { const s = clock(); return `${String((s / 60) | 0).padStart(2, "0")}:${String(s % 60).padStart(2, "0")}`; };
  const median = (xs) => { const s = [...xs].sort((a, b) => a - b); return s.length ? s[(s.length - 1) >> 1] : null; };
  const lineOpen = () => !!ws && ws.readyState === 1;
  const send = (obj) => { if (!lineOpen()) return false; ws.send(JSON.stringify(obj)); return true; };  // true: it went out
  const lamp = (on) => $("lamp").classList.toggle("on", on);
  // A replay (`voice-desk replay build`) is this page with recorded calls written into it and no server behind it:
  // the call log reads them instead of the API, links go to one page per call, and nothing can start a call.
  const REPLAY = (() => { const el = $("replay-data"); return el ? JSON.parse(el.textContent) : null; })();
  // Public mode (the desk on a shared server, PUBLIC_MODE=1): no call log on the server, since nothing is kept. The calls
  // made from this page are kept by the page alone, from the record the server sends as each call ends.
  const PUBLIC = document.documentElement.dataset.mode === "public";
  const MINE = { calls: [], transcripts: {} };
  let refused = false, lastTimedTurn = -1, countdown = null, busyTimer = null;
  const callHref = (id) => REPLAY ? `${REPLAY.root}calls/${encodeURIComponent(id)}.html` : `#/calls/${encodeURIComponent(id)}`;
  const listHref = () => REPLAY ? `${REPLAY.root}calls/index.html` : "#/calls";

  // ---- the log --------------------------------------------------------------
  function row(kind, html) {
    const li = document.createElement("li");
    li.className = `row ${kind}`;
    li.innerHTML = `<span class="t">${mmss()}</span><span class="who">${kind === "caller" ? "Caller" : kind === "agent" ? "Agent" : ""}</span><span class="what">${html}</span>`;
    $("log").appendChild(li);
    li.scrollIntoView({ block: "nearest" });
    return li;
  }
  function agentRow() {
    if (!currentAgentRow) {
      currentAgentRow = row("agent", `<span class="spoken"></span><span class="unheard"></span>`);
      currentAgentRow.dataset.text = "";
    }
    return currentAgentRow;
  }
  function timingBar(target, stages) {
    const tpl = $("turn-bar").content.cloneNode(true);
    const bar = tpl.querySelector(".bar");
    const parts = [["vad", stages.endpoint_wait], ["stt", stages.asr_final], ["agent", stages.llm_first_text], ["tts", stages.tts_first_audio]];
    let total = 0;
    for (const [cls, ms] of parts) {
      const w = Math.max(0, ms || 0);
      total += w;
      bar.querySelector(`.${cls}`).style.width = `${Math.min(100, (w / 1500) * 100)}%`;
    }
    const e2e = stages.end_of_speech_to_first_audio_heard ?? stages.end_of_speech_to_first_audio_sent;
    bar.setAttribute("aria-label", `end of speech to first audio ${Math.round(e2e || total)} ms against a 1,500 ms budget`);
    const legend = document.createElement("div");
    legend.className = "bar-legend";
    const fmt = (x) => x == null ? "—" : Math.round(x).toLocaleString("en-US");
    legend.innerHTML = `end of turn ${fmt(stages.endpoint_wait)} · transcript ${fmt(stages.asr_final)} · model ${fmt(stages.llm_first_text)} · speech ${fmt(stages.tts_first_audio)} ms → ` +
      `<b class="${e2e > 1500 ? "over" : ""}">first audio ${fmt(e2e)} ms</b> / 1,500`;
    target.append(bar, legend);
  }

  // ---- the hand-off record: what the person taking the call gets ------------------
  function handoffBlock(rec) {
    const box = document.createElement("section");
    box.className = "handoff";
    box.setAttribute("aria-label", "Hand-off record");
    const h = document.createElement("h3");
    h.textContent = "Hand-off record";
    const sub = document.createElement("span");
    sub.className = "label";
    sub.textContent = rec.legacy ? "stored before full records were kept" : "for the person taking the call, so the caller need not repeat it";
    h.appendChild(sub);
    const dl = document.createElement("dl");
    const item = (term, content) => {
      const div = document.createElement("div"), dt = document.createElement("dt"), dd = document.createElement("dd");
      dt.textContent = term;
      if (typeof content === "string") dd.textContent = content; else dd.appendChild(content);
      div.append(dt, dd);
      dl.appendChild(div);
    };
    const list = (tag, items) => {
      const el = document.createElement(tag);
      for (const x of items) { const li = document.createElement("li"); li.textContent = x; el.appendChild(li); }
      return el;
    };
    if (rec.legacy) {
      item("Agent's note", rec.agent_note || "none");
    } else {
      item("Why", rec.reason || "not recorded");
      const who = rec.caller && rec.caller.name ? `${rec.caller.name}, from a booking they confirmed` : "No name given";
      item("Caller", `${who}. No caller ID: the call came from the browser.`);
      const ids = (xs, f) => xs.length ? list("ul", xs.map(f)) : "none";
      item("Confirmed", ids(rec.confirmed || [], (x) => `${x.kind} ${x.value}: ${x.how}`));
      if ((rec.not_confirmed || []).length) item("Not to be used", ids(rec.not_confirmed, (x) => `${x.kind} ${x.value}: ${x.what_happened}`));
      item("They said", (rec.asked || []).length ? list("ol", rec.asked.map((x) => `\u201c${x}\u201d`)) : "nothing");
      item("Agent did", (rec.done || []).length ? list("ul", rec.done.map((x) => x.said)) : "nothing looked up");
      if (rec.agent_note) item("Agent's note", rec.agent_note);
    }
    box.append(h, dl);
    return box;
  }

  // ---- messages from the server ---------------------------------------------
  function onMessage(ev) {
    if (typeof ev.data !== "string") return playChunk(ev.data);
    const m = JSON.parse(ev.data);
    switch (m.type) {
      case "call":
        $("call-id").textContent = m.id;
        $("line-state").textContent = "connected";
        $("agent-text").textContent = "greeting the caller";
        if (m.agent) { $("engine-agent").textContent = m.agent.label; if (PUBLIC) showAgent(m.agent); }
        if (m.limits && m.limits.max_call_s) startCountdown(m.limits.max_call_s);
        lineAnswered();
        break;
      case "refused": refuse(m); break;
      case "spend": showSpend(m); break;
      case "record": {  // the call as the call log shows it: kept in this page only
        const row = { ...m.summary, source: "your call" };
        MINE.calls.unshift(row);
        MINE.transcripts[row.id] = m.transcript;
        break;
      }
      case "agent_error": {
        $("agent-text").textContent = "the model failed; the caller was offered a colleague";
        const r = agentRow();
        const n = document.createElement("span");
        n.className = "cut";
        n.textContent = `the agent failed here: ${m.message}`;
        r.querySelector(".what").appendChild(n);
        break;
      }
      case "partial":
        $("stt-text").querySelector(".settled").textContent = m.settled ? m.settled + " " : "";
        $("stt-text").querySelector(".unsettled").textContent = m.text.slice(m.settled.length).trim();
        $("line-state").textContent = "caller speaking";
        break;
      case "final":
        $("stt-text").querySelector(".settled").textContent = m.text;
        $("stt-text").querySelector(".unsettled").textContent = "";
        row("caller", esc(m.text) + (m.keyed ? `<span class="tag">keyed in</span>` : m.typed ? `<span class="tag">typed</span>` : ""));
        if (m.keyed) keypadOn(true);  // used: no longer offered
        currentAgentRow = null;
        $("line-state").textContent = "agent thinking";
        $("agent-text").textContent = "thinking";
        break;
      case "tool":
        $("agent-text").textContent = `${m.name}(${JSON.stringify(m.arguments)}) ${m.phase === "start" ? "…" : m.phase}`;
        if (m.phase !== "start") {
          const r = agentRow();
          const t = document.createElement("span");
          t.className = "tool";
          t.textContent = `${m.name} ${JSON.stringify(m.arguments)} → ${m.phase}`;
          r.querySelector(".what").appendChild(t);
        }
        break;
      case "sentence": {
        $("tts-text").textContent = m.text;
        const r = agentRow();
        r.dataset.text += (r.dataset.text ? " " : "") + m.text;
        r.querySelector(".spoken").textContent = r.dataset.text;
        if (/^just to check/i.test(m.text)) {
          const rb = document.createElement("span");
          rb.className = "readback";
          rb.textContent = "read back, waiting for the caller to confirm";
          r.querySelector(".what").appendChild(rb);
        }
        break;
      }
      case "handoff":
        agentRow().querySelector(".what").appendChild(handoffBlock(m.record));
        $("agent-text").textContent = `handed to a person: ${m.record.reason}`;
        break;
      case "keypad_offered": {
        $("keypad").classList.add("offered");
        $("keypad-note").textContent = "The agent offered the keypad: key the order number, then #.";
        const r = agentRow();
        const n = document.createElement("span");
        n.className = "readback";
        n.textContent = "offered the keypad: a keyed number cannot be misheard";
        r.querySelector(".what").appendChild(n);
        break;
      }
      case "claim_blocked": {  // the model wrote that something was done, and no tool result backed it
        const r = agentRow();
        const n = document.createElement("span");
        n.className = "blocked";
        n.textContent = blockedNote(m);
        r.querySelector(".what").appendChild(n);
        break;
      }
      case "speaking": $("line-state").textContent = "agent speaking"; break;
      case "pause":
        pausePlayback();
        lastBargeAt = performance.now();
        $("play-text").textContent = "paused: the caller started speaking";
        break;
      case "resume": resumePlayback(); $("play-text").textContent = "resumed: it was not an interruption"; break;
      case "stop": stopPlayback(); break;
      case "heard": {
        const r = currentAgentRow;
        if (r) {
          const full = r.dataset.text, heard = m.text.trimEnd();
          r.querySelector(".spoken").textContent = heard;
          const rest = full.slice(heard.length);
          r.querySelector(".unheard").textContent = rest;
          if (rest.trim()) {
            const tag = document.createElement("span");
            tag.className = "tag"; tag.textContent = "not heard";
            r.querySelector(".unheard").after(tag);
          }
          const cut = document.createElement("span");
          cut.className = "cut";
          const ms = its.length ? its[its.length - 1] : null;
          cut.textContent = `interrupted${ms != null ? ` · stopped in ${Math.round(ms)} ms` : ""} · only the heard part is remembered`;
          r.querySelector(".what").appendChild(cut);
        }
        currentAgentRow = null;
        break;
      }
      case "listening":
        $("line-state").textContent = "listening";
        lamp(false);
        showTimings(m.turn, m.stages || {}, m.pauses || []);
        break;
      case "end":
        $("line-state").textContent = `ended: ${m.how}`;
        lamp(false);
        hangup(false);
        refreshCalls();
        if (PUBLIC) endedNotice(m.how);
        break;
    }
  }

  // ---- playback ---------------------------------------------------------------
  function playChunk(data) {
    const view = new DataView(data);
    const id = view.getUint32(0, true), rate = view.getUint32(4, true);
    const pcm = new Int16Array(data, 8);
    const buffer = ctx.createBuffer(1, pcm.length, rate);
    const ch = buffer.getChannelData(0);
    for (let i = 0; i < pcm.length; i++) ch[i] = pcm[i] / 32768;
    const c = { id, rate, samples: pcm.length, buffer, source: null, start: 0, offset: 0, playingSent: false, done: false };
    scheduled.push(c);
    if (!paused) schedule(c);
  }
  function schedule(c) {
    const when = Math.max(nextTime, ctx.currentTime + 0.02);
    const src = ctx.createBufferSource();
    src.buffer = c.buffer;
    src.connect(ctx.destination);
    src.start(when, c.offset / c.rate);
    c.source = src;
    c.start = when - c.offset / c.rate;  // when sample 0 would have played
    nextTime = when + (c.samples - c.offset) / c.rate;
  }
  function pausePlayback() {
    paused = true;
    lamp(false);   // the lamp goes off at once
    for (const c of scheduled) {
      if (c.done) continue;
      c.offset = Math.max(0, Math.min(c.samples, Math.round((ctx.currentTime - c.start) * c.rate)));
      if (c.source) { try { c.source.stop(); } catch (_) {} c.source = null; }
    }
    nextTime = 0;
    if (lastBargeAt == null) lastBargeAt = performance.now();
  }
  function resumePlayback() {
    paused = false;
    nextTime = 0;
    for (const c of scheduled) if (!c.done) schedule(c);
  }
  function stopPlayback() {
    for (const c of scheduled) if (c.source) { try { c.source.stop(); } catch (_) {} }
    scheduled = [];
    paused = false;
    nextTime = 0;
    lamp(false);
    $("play-text").textContent = "stopped: the rest of the answer was dropped";
  }
  // Tell the server what has been played, ten times a second.
  setInterval(() => {
    if (!ctx || !ws) return;
    let playing = false;
    for (const c of scheduled) {
      if (c.done || !c.source) continue;
      const played = Math.max(0, Math.min(c.samples, Math.round((ctx.currentTime - c.start) * c.rate)));
      if (played > 0 && !c.playingSent) {
        c.playingSent = true;
        send({ type: "playing", chunk: c.id });
      }
      if (played > 0) playing = true;
      if (played >= c.samples) c.done = true;
      if (played > 0) send({ type: "played", chunk: c.id, samples: played });
    }
    scheduled = scheduled.filter((c) => !c.done || c === scheduled[scheduled.length - 1]);
    if (!paused) lamp(playing);
    const left = scheduled.filter((c) => !c.done).reduce((s, c) => s + (c.samples - c.offset) / c.rate, 0);
    if (!paused && playing) $("play-text").textContent = `playing chunk ${scheduled.find((c) => !c.done)?.id ?? "—"} · ${left.toFixed(1)} s queued`;
  }, 100);

  // ---- the keypad: digits sent with #, each key sounding its two phone tones -----------
  const DTMF = { "1": [697, 1209], "2": [697, 1336], "3": [697, 1477], "4": [770, 1209], "5": [770, 1336], "6": [770, 1477],
    "7": [852, 1209], "8": [852, 1336], "9": [852, 1477], "*": [941, 1209], "0": [941, 1336], "#": [941, 1477] };
  let keyed = "";
  const keyButtons = () => document.querySelectorAll(".keys button");
  function showKeyed() { $("keypad-entry").textContent = keyed; }
  function keyTone(key) {
    // Short and quiet: 70 ms is under the 96 ms of sound that opens a caller turn, so the tones are not taken for speech.
    if (!ctx) return;
    const gain = ctx.createGain();
    gain.gain.value = 0.05;
    gain.connect(ctx.destination);
    for (const f of DTMF[key]) {
      const o = ctx.createOscillator();
      o.frequency.value = f;
      o.connect(gain);
      o.start();
      o.stop(ctx.currentTime + 0.07);
    }
  }
  function press(key) {
    if (!answered || !(key in DTMF)) return;
    keyTone(key);
    if (key === "*") keyed = "";
    else if (key === "#") {
      if (keyed && !send({ type: "keypad", digits: keyed })) { notSent("The digits are still in the entry."); return; }
      keyed = "";
    } else if (keyed.length < 24) keyed += key;
    showKeyed();
  }
  function keypadOn(on) {  // also clears the entry, and the mark of an offer
    keyButtons().forEach((b) => { b.disabled = !on; });
    keyed = "";
    showKeyed();
    $("keypad").classList.remove("offered");
    $("keypad-note").textContent = "An order number, then #. Keyed numbers need no read-back. 0 then # asks for a person.";
  }
  keyButtons().forEach((b) => b.addEventListener("click", () => press(b.dataset.key)));
  $("keypad").addEventListener("keydown", (e) => {
    if (e.key in DTMF && e.key !== "#") { e.preventDefault(); press(e.key); }
    else if (e.key === "Enter" && !(e.target.dataset && e.target.dataset.key)) { e.preventDefault(); press("#"); }
    else if (e.key === "Backspace") { e.preventDefault(); keyed = keyed.slice(0, -1); showKeyed(); }
  });

  // ---- what this desk runs, and the microphone ------------------------------------
  let config = null;
  function notice(text, actions = []) {
    $("notice-text").textContent = text;
    const box = $("notice-actions");
    box.innerHTML = "";
    for (const [label, fn] of actions) {
      const b = document.createElement("button");
      b.type = "button";
      b.textContent = label;
      b.addEventListener("click", fn);
      box.appendChild(b);
    }
    $("notice").hidden = !text;
  }
  const notSent = (what) => notice(`Not sent: the line to the desk is closed. ${what}`);
  const couldNotConnect = (waited = "") => PUBLIC
    ? `The call could not connect: the desk did not answer${waited}. It sleeps when nobody calls and may be waking up: try again in a few seconds.`
    : `The call could not connect: the voice-desk server did not answer${waited}. Is it still running?`;
  const micUsable = () => window.isSecureContext && !!(navigator.mediaDevices && navigator.mediaDevices.getUserMedia);
  const forward = () => `ssh -L ${location.port || 8030}:127.0.0.1:${location.port || 8030} you@this-server`;
  function insecureNote() {
    if (PUBLIC) return `The browser will not give this page the microphone: it is not served over https. Open https://${location.host}/ instead. You can still make a call by typing.`;
    return `The browser will not give this page the microphone: it is served over plain http from ${location.hostname}, which is not a secure context. ` +
      `Open it at http://127.0.0.1:${location.port || 8030} on the machine running voice-desk, or, for a server elsewhere, forward the port with ` +
      `“${forward()}” and open that address. You can still make a call by typing.`;
  }
  function showPrivacy(p) {  // what the call log keeps, said before anyone calls
    const kept = PUBLIC ? "nothing is kept once a call ends; your page gets the transcript"
      : p.retention_days === 0 ? "nothing is kept once a call ends"
      : p.retention_days ? `kept for ${p.retention_days} day${p.retention_days === 1 ? "" : "s"}` : "kept until deleted";
    $("setup-privacy").textContent = `${p.masked ? "names, phone numbers, emails, card and ID numbers masked" : "stored as said, not masked"}; ${kept}` +
      (p.consent_line ? `. The greeting says: “${p.consent_line}”` : "");
    $("setup-privacy-row").hidden = false;
  }
  async function loadConfig() {
    try {
      config = (await getJSON("/api/config")).data;
    } catch (e) {
      $("setup-engines").textContent = "unknown: the server did not answer";
      $("setup-agent").textContent = "unknown";
      return;
    }
    const e = config.engines, a = config.agent;
    $("setup-engines").innerHTML = e.standin
      ? `<b>Stand-ins</b>: loudness, typed text and a tone. The agent's voice is a tone, not speech.`
      : `<b>Speech models</b>: ${e.stages.filter((x) => x.kind !== "turn").map((x) => esc(x.label)).join(", ")}`;
    $("setup-agent").innerHTML = a.standin ? `<b>Rule-based stand-in</b>: fixed rules, no language model`
      : `<b>${esc(a.label)}</b>${a.effort ? ` at effort ${esc(a.effort)}` : ""}${/^local:/.test(a.label) ? ": a local model, no API cost" : ""}`;
    $("setup-why").textContent = [e.reason, a.reason, ...config.notes].filter(Boolean).join(" ");
    if (config.privacy) showPrivacy(config.privacy);
    if (config.mcp && config.mcp.tools.length) {
      const asks = config.mcp.tools.filter((t) => !t.read_only);
      $("setup-mcp").textContent = `${config.mcp.tools.length} from ${config.mcp.servers.join(", ")}; ` +
        (asks.length ? `read back and run only after the caller's yes: ${asks.map((t) => t.name).join(", ")}` : "every one only reads");
      $("setup-mcp-row").hidden = false;
    }
    if (PUBLIC && config.public) setupPublic(config.public);
    for (const x of e.stages) document.querySelectorAll(`.engine[data-kind="${x.kind}"]`).forEach((el) => { el.textContent = x.label; });
    $("engine-agent").textContent = a.label;
    const asr = e.stages.find((x) => x.kind === "asr");
    $("typed-hint").textContent = asr && asr.name === "scripted"
      ? "(the stand-in recogniser does not turn the microphone into words; the microphone still interrupts the agent)"
      : "(skips speech to text)";
  }
  function micState(text) { $("setup-mic").textContent = text; }

  async function openMic() {
    const base = { noiseSuppression: true, autoGainControl: true, channelCount: 1 };
    try {
      return await navigator.mediaDevices.getUserMedia({ audio: { ...base, echoCancellation: "all" } });
    } catch (e) {
      if (e.name !== "OverconstrainedError" && e.name !== "TypeError") throw e;  // only the "all" mode was refused
    }
    return navigator.mediaDevices.getUserMedia({ audio: { ...base, echoCancellation: true } });
  }
  function micProblem(e) {
    switch (e && e.name) {
      case "NotAllowedError": case "SecurityError":
        return "The microphone was refused. To talk to the agent, allow the microphone for this page (the icon at the left of the address bar), then start the call again. Or call by typing.";
      case "NotFoundError": case "OverconstrainedError":
        return "No microphone was found. Plug one in and start the call again, or call by typing.";
      case "NotReadableError": case "AbortError":
        return "The microphone could not be opened: another program may be using it. Close it and start the call again, or call by typing.";
      default:
        return `The microphone could not be opened (${e && e.name ? e.name + ": " : ""}${e && e.message ? e.message : "unknown error"}). You can call by typing.`;
    }
  }

  async function startCall(withMic = true) {
    $("start").disabled = true;
    notice("");
    clearInterval(busyTimer);
    refused = false;
    if (PUBLIC) {
      if (useKey() && !$("key").value.trim()) {
        notice("Paste your Anthropic API key first, or choose the rule-based stand-in, which needs none.");
        $("start").disabled = false;
        $("key").focus();
        return;
      }
      const state = await lineState();  // before asking for the microphone: no point if the line is busy
      if (state && state.busy) { showBusy(state.wait_s); $("start").disabled = false; return; }
    }
    let stream = null;
    if (withMic) {
      if (!micUsable()) {
        micState("not available: the page is not a secure context");
        notice(insecureNote(), [["Call by typing", () => startCall(false)]]);
        $("start").disabled = false;
        return;
      }
      micState("asking the browser…");
      try {
        stream = await openMic();
      } catch (e) {
        micState(e && e.name === "NotAllowedError" ? "refused" : "could not be opened");
        notice(micProblem(e), [["Call by typing", () => startCall(false)]]);
        $("start").disabled = false;
        return;
      }
    }
    t0 = performance.now();
    $("log").innerHTML = "";
    ttfa.length = 0; its.length = 0;
    ctx = new AudioContext();
    if (stream) {
      const ec = stream.getAudioTracks()[0].getSettings().echoCancellation;
      micOn = `on · echo cancellation ${ec}`;  // said once the line is open
      micState("connecting…");
      $("echo-note").textContent = ec === "all" ? "" : `echo cancellation: ${ec} (the agent's own voice may reach the microphone; use headphones if it interrupts itself)`;
      await ctx.audioWorklet.addModule("/static/capture-worklet.js");
      mic = ctx.createMediaStreamSource(stream);
      node = new AudioWorkletNode(ctx, "capture");
      analyser = ctx.createAnalyser();
      analyser.fftSize = 1024;
      mic.connect(node);
      mic.connect(analyser);
    } else {
      micOn = null;
      micState("off: this call is typed");
      $("echo-note").textContent = "";
      $("vad-text").textContent = "microphone off: typing only";
    }
    let opened = false;
    answered = false;
    ws = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws`);
    ws.binaryType = "arraybuffer";
    $("line-state").textContent = "connecting…";
    clearTimeout(connectTimer);
    connectTimer = setTimeout(() => {  // a connection that never answers must not leave the controls off for ever
      if (answered || refused) return;
      notice(couldNotConnect(` within ${CONNECT_TIMEOUT_MS / 1000} seconds`));
      hangup(false);
    }, CONNECT_TIMEOUT_MS);
    ws.onopen = () => {
      opened = true;
      if (PUBLIC) send(hello());  // who answers, first: the key goes in this message, never in a URL
    };
    ws.onmessage = onMessage;
    ws.onclose = () => {
      if (refused) { /* the reason is on screen already */ }
      else if (!opened) notice(couldNotConnect());
      else if ($("line-state").textContent.indexOf("ended") !== 0) notice(PUBLIC ? "The call was cut off: the connection to the desk closed, perhaps because the server restarted. Nothing from the call was kept. Start a new call."
        : "The line dropped: the connection to the server closed.");
      hangup(false);
    };
    if (PUBLIC) $("byok").disabled = true;
    if (node) node.port.onmessage = (e) => { if (answered && lineOpen()) ws.send(e.data); };
    $("hangup").disabled = false;  // on from the start: it cancels a connection that is taking long
    if (analyser) meter();
  }
  function lineAnswered() {  // the desk has said "call": the line is the caller's, and everything may be sent
    answered = true;
    clearTimeout(connectTimer);
    if (micOn) micState(micOn);
    $("typed-text").disabled = false;
    $("typed-send").disabled = false;
    keypadOn(true);
    if (!micOn) $("typed-text").focus();
  }
  function hangup(tell = true) {
    if (tell && PUBLIC && ws && ws.readyState === WebSocket.OPEN) {
      // The public desk keeps nothing: it sends this page the call's record as the call ends, then "end". Closing the
      // line at once would lose it, and "Your calls" would stay empty. So say goodbye, and close on "end", or after 4 s.
      send({ type: "hangup" });
      const line = ws;
      $("hangup").disabled = true;
      $("line-state").textContent = "hanging up";
      setTimeout(() => { if (ws === line) hangup(false); }, 4000);
      return;
    }
    if (tell) send({ type: "hangup" });
    clearTimeout(connectTimer);
    if ($("line-state").textContent.startsWith("connecting")) $("line-state").textContent = "idle";  // it never connected
    answered = false;
    micOn = null;
    if (ws) { ws.onclose = null; try { ws.close(); } catch (_) {} ws = null; }
    if (mic) { mic.mediaStream.getTracks().forEach((t) => t.stop()); mic = null; micState("off"); }
    node = null; analyser = null;
    if (ctx) { ctx.close(); ctx = null; }
    scheduled = [];
    $("start").disabled = false;
    $("hangup").disabled = true;
    $("typed-text").disabled = true;
    $("typed-send").disabled = true;
    keypadOn(false);
    $("vad-text").textContent = "mic off";
    clearInterval(countdown);
    $("line-left").textContent = "";
    if (PUBLIC) $("byok").disabled = false;
  }
  function meter() {
    if (!analyser) return;
    const data = new Float32Array(analyser.fftSize);
    const tick = () => {
      if (!analyser || !ctx) return;
      analyser.getFloatTimeDomainData(data);
      let sum = 0;
      for (const v of data) sum += v * v;
      const db = 20 * Math.log10(Math.sqrt(sum / data.length) + 1e-9);
      const pct = Math.max(0, Math.min(100, ((db + 60) / 60) * 100));
      const bar = $("meter").firstElementChild;
      bar.style.width = `${pct}%`;
      bar.className = db > -6 ? "clip" : db > -18 ? "hot" : "";
      $("vad-text").textContent = `${db.toFixed(0)} dBFS`;
      if (reduced) setTimeout(tick, 250); else requestAnimationFrame(tick);
    };
    tick();
  }

  // ---- readouts and the call log --------------------------------------------------
  // Each turn's timings come with the "listening" that ends it: the timing bar under the answer, and the readouts.
  function showTimings(turn, stages, pauses) {
    const e2e = stages.end_of_speech_to_first_audio_heard ?? stages.end_of_speech_to_first_audio_sent;
    if (turn > 0 && turn !== lastTimedTurn && e2e != null) {  // once a turn: "Are you still there?" ends the same turn again
      lastTimedTurn = turn;
      ttfa.push(e2e);
      $("ttfa").textContent = `${Math.round(e2e).toLocaleString("en-US")} ms`;
      $("ttfa-p50").textContent = `median this call ${Math.round(median(ttfa)).toLocaleString("en-US")} ms`;
      const rows = [...document.querySelectorAll("#log .row.agent")];
      const r = rows[rows.length - 1];
      if (r && !r.querySelector(".bar")) timingBar(r.querySelector(".what"), stages);
    }
    if (pauses.length) {
      its.splice(0, its.length, ...pauses);
      $("its").textContent = `${Math.round(pauses[pauses.length - 1])} ms`;
      $("its-p50").textContent = `median this call ${Math.round(median(pauses))} ms`;
    }
  }

  // ---- public mode: who answers, the visitor's key, the line, the spend, the time left ----------------------------
  const money = (x) => x == null ? "unknown" : `$${x < 0.01 ? x.toFixed(4) : x.toFixed(2)}`;
  const minutesText = (s) => s % 60 ? `${(s / 60) | 0} min ${Math.round(s % 60)} s` : `${s / 60} minutes`;
  const useKey = () => PUBLIC && document.querySelector('input[name="agent"]:checked').value === "claude";
  let pub = null;
  function hello() {
    const h = { type: "hello" };
    if (useKey()) Object.assign(h, { key: $("key").value.trim(), model: $("model").value, cap_usd: Number($("cap").value) });
    return h;
  }
  function modelLabel(id) { const m = pub && pub.models.find((x) => x.id === id); return m ? m.label : id; }
  function showAgent(agent) {
    $("live-agent").textContent = agent.standin ? "On this call the rule-based stand-in answers: fixed rules, no language model."
      : `On this call ${agent.label} answers, on your own key, until it has spent ${money(agent.cap_usd)}.`;
  }
  function chosen() {
    const claude = useKey();
    $("byok-key").hidden = !claude;
    const model = $("model").value;
    $("setup-agent").innerHTML = claude ? `<b>${esc(modelLabel(model))}</b> on your key, at effort low`
      : `<b>Rule-based stand-in</b>: fixed rules, no language model`;
    $("engine-agent").textContent = claude ? modelLabel(model) : "rule-based stand-in";
    $("live-agent").textContent = claude ? `With your key, ${modelLabel(model)} answers.`
      : "With no key, the rule-based stand-in answers: fixed rules, no language model.";
    const m = pub.models.find((x) => x.id === model);
    const cap = Number($("cap").value) || pub.limits.cap_usd;
    $("estimate").textContent = m && m.estimate_usd.short_call != null
      ? `Estimated on your key: about ${money(m.estimate_usd.short_call)} for a short call, ${money(m.estimate_usd.full_call)} for a full ${minutesText(pub.limits.max_call_s)}, from what the test calls used. The call ends if it reaches ${money(cap)}.`
      : "";
    $("estimate").title = `Estimate: ${pub.estimate_basis}.`;
  }
  function setupPublic(p) {
    pub = p;
    $("byok").hidden = false;
    $("setup-limits-row").hidden = false;
    $("setup-limits").textContent = `One caller at a time. A call ends after ${minutesText(p.limits.max_call_s)}. ${p.limits.calls_per_hour} calls an hour from one address. Nothing you say or type is kept after the call.`;
    $("model").innerHTML = p.models.map((m) => `<option value="${esc(m.id)}"${m.default ? " selected" : ""}>${esc(m.label)}</option>`).join("");
    $("cap").value = p.limits.cap_usd.toFixed(2);
    $("cap").max = p.limits.max_cap_usd;
    $("typed-text").maxLength = p.limits.max_typed_chars;
    document.querySelectorAll('input[name="agent"]').forEach((r) => r.addEventListener("change", chosen));
    $("model").addEventListener("change", chosen);
    $("cap").addEventListener("input", chosen);
    $("check-key").addEventListener("click", checkKey);
    chosen();
  }
  async function checkKey() {
    const key = $("key").value.trim();
    const state = $("key-state");
    if (!key) { state.textContent = "Paste a key first."; return; }
    state.textContent = "Checking with Anthropic…";
    try {
      const r = await fetch("/api/key", { method: "POST", headers: { "Content-Type": "application/json", "X-Anthropic-Key": key },
        body: JSON.stringify({ model: $("model").value }) });
      const d = await r.json();
      state.textContent = d.ok ? `The key works, and it may use ${d.models.map(modelLabel).join(", ")}.` : d.problem;
    } catch (_) {
      state.textContent = "The key could not be checked: the desk did not answer.";
    }
  }
  async function lineState() {
    try { return await (await fetch("/api/line")).json(); } catch (_) { return null; }
  }
  function showBusy(wait, message) {
    clearInterval(busyTimer);
    const left = wait > 0 ? ` It is free in ${wait < 60 ? `${wait} s` : `${Math.ceil(wait / 60)} min`} at most.` : "";
    notice(message || `The line is busy: someone else is talking to the desk, and it takes one call at a time.${left} Try again then.`,
      [["Try again", () => startCall(true)]]);
    busyTimer = setInterval(async () => {  // and say when it is free
      const s = await lineState();
      if (s && !s.busy) {
        clearInterval(busyTimer);
        notice("The line is free now.", [["Start a call", () => startCall(true)]]);
      }
    }, 10000);
  }
  function refuse(m) {
    refused = true;
    if (m.why === "busy") showBusy(m.wait_s, m.message);
    else if (m.why === "key") notice(m.message, [["Use the stand-in instead", () => { document.querySelector('input[name="agent"][value="standin"]').checked = true; chosen(); notice(""); }]]);
    else notice(m.message);
  }
  function showSpend(m) {
    $("setup-spend-row").hidden = false;
    const n = (x) => x.toLocaleString("en-US");
    const cost = m.billing === "local" ? "local model, no API cost" : `${money(m.usd)}${m.cap_usd != null ? ` of the ${money(m.cap_usd)} cap` : ""}`;
    $("setup-spend").textContent = `${cost} · ` +
      `${n(m.input_tokens + m.cache_read_tokens + m.cache_write_tokens)} tokens in, ${n(m.output_tokens)} out, ${m.requests} ${m.requests === 1 ? "request" : "requests"}` +
      (m.estimated ? " · about: an answer cut off before Anthropic reported all of its use" : "");
  }
  function startCountdown(seconds) {
    const end = performance.now() + seconds * 1000;
    clearInterval(countdown);
    const tick = () => {
      const s = Math.max(0, Math.round((end - performance.now()) / 1000));
      $("line-left").textContent = `${(s / 60) | 0}:${String(s % 60).padStart(2, "0")} left`;
    };
    tick();
    countdown = setInterval(tick, 1000);
  }
  function endedNotice(how) {
    const said = {
      "time limit": `The call reached the ${minutesText(pub ? pub.limits.max_call_s : 180)} limit for calls on this desk, and ended. You can start another.`,
      "spending cap reached": "The call reached the spending cap you set for your key, and ended. Nothing more was spent.",
      "transferred": "The call was handed to a person, as a real desk would hand it. There is nobody on the other end here: the record a person would get is in the log, and in Your calls.",
      "no response": "The call ended after the line was quiet for a while.",
    }[how];
    if (said) notice(said, [["Your calls", () => { location.hash = "#/calls"; }]]);
  }

  // ---- the call log: every stored call, and one call read back as a transcript --------
  const PAGE = 50;
  let callsShown = 0, callsTotal = 0, openId = null;
  const num = (x) => x == null ? "—" : Math.round(x).toLocaleString("en-US");
  const when = (epoch) => new Date(epoch * 1000).toLocaleString(undefined, { day: "numeric", month: "short", year: "numeric", hour: "2-digit", minute: "2-digit" });
  const clockAt = (ms) => { const s = Math.max(0, (ms || 0) / 1000) | 0; return `${String((s / 60) | 0).padStart(2, "0")}:${String(s % 60).padStart(2, "0")}`; };
  const length = (s) => s == null ? "still open" : s < 60 ? `${Math.round(s)} s` : `${(s / 60) | 0} min ${String(Math.round(s % 60)).padStart(2, "0")} s`;
  const plural = (n, one, many) => `${n} ${n === 1 ? one : many}`;
  const engineList = (labels) => (labels || []).map((x) => `<span class="eng"><span class="label">${esc(x.stage)}</span> ${esc(x.label)}</span>`).join("");

  async function getJSON(url) {
    if (REPLAY) return fromData(REPLAY, url);
    if (PUBLIC && url.startsWith("/api/calls")) return fromData(MINE, url);
    const r = await fetch(url);
    if (r.status === 404) { const e = new Error("not found"); e.status = 404; throw e; }
    if (!r.ok) throw new Error(`the server answered ${r.status}`);
    return { data: await r.json(), total: Number(r.headers.get("X-Total-Count") || 0) };
  }
  // The same answers as the API, from calls held by the page: written into a replay page, or (public mode) the
  // records of the calls made from this page.
  function fromData(src, url) {
    const u = new URL(url, location.href);
    const missing = () => { const e = new Error("not found"); e.status = 404; throw e; };
    if (u.pathname.endsWith("/api/config")) return { data: src.config, total: 0 };
    if (u.pathname.endsWith("/api/calls")) {
      const limit = Number(u.searchParams.get("limit") || 100), offset = Number(u.searchParams.get("offset") || 0);
      return { data: src.calls.slice(offset, offset + limit), total: src.calls.length };
    }
    const m = u.pathname.match(/\/api\/calls\/([^/]+)\/transcript$/);
    if (m && src.transcripts[decodeURIComponent(m[1])]) return { data: src.transcripts[decodeURIComponent(m[1])], total: 0 };
    return missing();
  }

  async function loadCalls(more = false) {
    const state = $("calls-state");
    if (!more) { callsShown = 0; state.textContent = "Loading the call log…"; state.hidden = false; }
    try {
      const { data, total } = await getJSON(`/api/calls?limit=${PAGE}&offset=${more ? callsShown : 0}`);
      callsTotal = total;
      $("calls-total").textContent = total ? `(${total.toLocaleString("en-US")})` : "";
      $("calls-count").textContent = total ? `${plural(total, "call", "calls")} ${PUBLIC ? "in this page only" : "stored"}` : "";
      const html = data.map(callItem).join("");
      if (more) $("call-list").insertAdjacentHTML("beforeend", html); else $("call-list").innerHTML = html;
      callsShown += data.length;
      $("calls-more").hidden = callsShown >= total;
      if (!total) {
        state.innerHTML = PUBLIC ? "No calls from this page yet. The desk keeps nothing: each call you make is listed here, from this page's memory only, until you close or reload it. Start one from <a href=\"#/\">On air</a>."
          : "No calls yet. Start one from <a href=\"#/\">On air</a>, or run the twenty test calls with <code>voice-desk measure</code>.";
      } else state.hidden = true;
      markOpen();
    } catch (e) {
      state.hidden = false;
      state.textContent = `The call log could not be loaded (${e.message}). Is the server still running?`;
    }
  }
  function blockedNote(b) {
    return `claim blocked: the agent wrote “${b.said}”, and no tool result in this turn backed it, so the caller heard “${b.replaced_with}”`;
  }
  function callItem(c) {
    const facts = [c.source, plural(c.turns, "turn", "turns")];
    if (c.barge_ins) facts.push(`${plural(c.barge_ins, "barge-in", "barge-ins")}${c.stopped ? `, ${c.stopped} stopped` : ""}`);
    if (c.read_back) facts.push(plural(c.read_back, "read-back", "read-backs"));
    if (c.claims_blocked) facts.push(plural(c.claims_blocked, "claim blocked", "claims blocked"));
    facts.push(c.how_it_ended || "in progress");
    return `<li><a class="call-item" href="${callHref(c.id)}" data-id="${esc(c.id)}">` +
      `<span class="ci-top"><span class="mono ci-id">${esc(c.id)}</span><span class="tag">${c.standin ? "stand-in engines" : "speech models"}</span></span>` +
      `<span class="ci-when">${esc(when(c.started))}${c.first_audio_median_ms != null ? ` · <span class="mono">first audio ${num(c.first_audio_median_ms)} ms</span>` : ""}</span>` +
      `<span class="ci-facts">${esc(facts.join(" · "))}</span></a></li>`;
  }
  function markOpen() {
    document.querySelectorAll("#call-list .call-item").forEach((a) => {
      if (a.dataset.id === openId) a.setAttribute("aria-current", "true"); else a.removeAttribute("aria-current");
    });
  }

  async function showCall(id, focus = false) {
    openId = id;
    markOpen();
    const box = $("call-detail");
    box.innerHTML = `<p class="hint" role="status">Loading call ${esc(id)}…</p>`;
    let d;
    try {
      d = (await getJSON(`/api/calls/${encodeURIComponent(id)}/transcript`)).data;
    } catch (e) {
      box.innerHTML = `<p class="back"><a href="${listHref()}">All calls</a></p><p class="hint" role="alert">` +
        (e.status === 404 ? `There is no call ${esc(id)} in the log.` : `This call could not be loaded (${esc(e.message)}).`) + `</p>`;
      return;
    }
    if (openId !== id) return;
    const c = d.call, s = d.summary;
    const rb = s.read_backs;
    const cell = (label, value, sub = "") => `<div><span class="label">${label}</span><span class="value">${value}</span>${sub ? `<span class="sub mono">${sub}</span>` : ""}</div>`;
    box.innerHTML = `<p class="back"><a href="${listHref()}">All calls</a></p>` +
      `<h2 class="detail-title" id="detail-title"><span class="label">Call</span> <span class="mono">${esc(c.id)}</span></h2>` +
      `<div class="detail-head">` +
        cell("Started", esc(when(c.started))) +
        cell("Length", esc(length(c.duration_s))) +
        cell("How it ended", esc(c.how_it_ended || "in progress")) +
        cell("From", esc(c.source)) +
        cell("First audio", `<span class="mono">${s.first_audio_ms.median != null ? `${num(s.first_audio_ms.median)} ms` : "—"}</span>`,
          s.first_audio_ms.n ? `median of ${s.first_audio_ms.n} · max ${num(s.first_audio_ms.max)} ms` : "") +
        cell("Barge-ins", esc(`${s.barge_ins.paused} paused`),
          s.barge_ins.paused ? `${s.barge_ins.stopped} stopped · ${s.barge_ins.resumed} resumed` : "") +
        cell("Read-backs", esc(`${rb["read back"]} read back`),
          rb["read back"] ? `${rb.confirmed} confirmed · ${rb.corrected} corrected · ${rb.rejected} rejected` : "") +
        (rb.keyed ? cell("Keyed in", esc(`${rb.keyed} on the keypad`)) : "") +
        (s.claims_checked ? cell("Claims blocked", esc(String(s.claims_blocked || 0)), "said done, no tool result backed it") : "") +
      `</div>` +
      `<p class="detail-setup">${engineList(c.engine_labels)}<span class="eng"><span class="label">Agent</span> ${esc(c.agent)}</span>` +
      (s.masked ? `<span class="eng"><span class="label">Log</span> names and numbers masked; the call heard them</span>` : "") + `</p>` +
      (s.handoff ? `<div class="handoff-slot"></div>` : "") +
      `<div class="log-head"><span>Time</span><span>Who</span><span>What was said</span></div><ol class="transcript"></ol>` +
      `<h3 class="stage-title">Stage timings, per turn (ms)</h3><div class="table-wrap"><table class="stages"></table></div>`;
    if (REPLAY && REPLAY.note && id === REPLAY.open) box.querySelector(".detail-head").insertAdjacentHTML("beforebegin", REPLAY.note);
    if (s.handoff) box.querySelector(".handoff-slot").replaceWith(handoffBlock(s.handoff));
    const ol = box.querySelector(".transcript");
    for (const r of d.rows) ol.appendChild(r.who === "caller" ? callerRow(r) : agentRowFrom(r));
    stageTable(box.querySelector("table.stages"), d);
    const title = box.querySelector("#detail-title");
    title.tabIndex = -1;
    if (focus) title.focus();  // only when the person opened it from the list, not on a page load
  }

  function li(kind, atMs, html) {
    const el = document.createElement("li");
    el.className = `row ${kind}`;
    el.innerHTML = `<span class="t">${clockAt(atMs)}</span><span class="who">${kind === "caller" ? "Caller" : "Agent"}</span><span class="what">${html}</span>`;
    return el;
  }
  function note(parent, cls, text) {
    const s = document.createElement("span");
    s.className = cls;
    s.textContent = text;
    parent.appendChild(s);
  }
  function callerRow(r) {
    const el = li("caller", r.at_ms, r.no_words ? `<span class="partial">no words: a sound that was not speech</span>` : esc(r.text));
    const what = el.querySelector(".what");
    if (r.keyed) what.insertAdjacentHTML("beforeend", `<span class="tag">keyed in</span>`);
    else if (r.typed) what.insertAdjacentHTML("beforeend", `<span class="tag">typed</span>`);
    if (r.threshold_raised) note(what, "readback", "three sounds with no words: the detection threshold was raised for the rest of the call");
    for (const x of r.readback) {
      if (x.outcome === "confirmed") note(what, "readback", `confirms the read-back: ${x.shown}`);
      else if (x.outcome === "corrected") note(what, "readback", `corrects the read-back: ${x.shown} → ${x.to_shown}`);
      else if (x.outcome === "rejected") note(what, "readback", `says the read-back of ${x.shown} is wrong`);
      else if (x.outcome === "keyed") note(what, "readback", `keyed in ${x.shown}: exact, so no read-back`);
    }
    return el;
  }
  function agentRowFrom(r) {
    const el = li("agent", r.at_ms, `<span class="spoken"></span><span class="unheard"></span>`);
    const what = el.querySelector(".what");
    if (r.interrupted && r.heard != null) {
      what.querySelector(".spoken").textContent = r.heard;
      const rest = r.text.slice(r.heard.length);
      what.querySelector(".unheard").textContent = rest;
      if (rest.trim()) what.querySelector(".unheard").insertAdjacentHTML("afterend", `<span class="tag">not heard</span>`);
    } else what.querySelector(".spoken").textContent = r.text;
    if (r.disclosed_again) note(what, "readback", "said again that it is an AI: the caller cut in before hearing it");
    if (r.offered_keypad) note(what, "readback", "offered the keypad: a keyed number cannot be misheard");
    for (const x of r.readback) note(what, "readback", `read back: ${x.shown}, waiting for the caller to confirm`);
    for (const t of r.tools) {
      const status = t.status === "read back" ? "not run until the caller confirms"
        : t.status === "checked" ? "checked, not run: it could not be done" : t.status;
      note(what, "tool", `${t.tool} ${JSON.stringify(t.arguments)} → ${status}${t.status === "read back" || t.status === "checked" ? "" : ` · ${num(t.ms)} ms`}`);
    }
    for (const b of r.barge_ins) {
      const paused = b.pause_ms != null ? `paused in ${num(b.pause_ms)} ms` : "typed over the answer";
      const said = b.words ? ` “${b.words}”` : "";
      const outcome = b.outcome === "stopped" ? `stopped on${said || " the caller's speech"} · only the heard part is remembered`
        : b.outcome === "resumed" ? `resumed:${said || " no words"} was not an interruption` : "still paused when the call ended";
      note(what, "cut", `caller cut in · ${paused} · ${outcome}`);
    }
    for (const b of r.blocked || []) note(what, "blocked", blockedNote(b));
    for (const e of r.errors) note(what, "cut", `the agent failed here: ${e}`);
    if (r.timings && (r.timings.end_of_speech_to_first_audio_heard != null || r.timings.end_of_speech_to_first_audio_sent != null)) timingBar(what, r.timings);
    return el;
  }
  function stageTable(table, d) {
    const names = { endpoint_wait: "End of turn", asr_final: "Transcript", llm_first_text: "Model", tts_first_audio: "Speech",
      end_of_speech_to_first_audio_sent: "First audio sent", end_of_speech_to_first_audio_heard: "First audio heard" };
    const rows = d.rows.filter((r) => r.who === "agent" && r.turn > 0 && Object.keys(r.timings).length);
    if (!rows.length) { table.outerHTML = `<p class="hint">No timed turns in this call.</p>`; return; }
    table.innerHTML = `<thead><tr><th scope="col">Turn</th>${d.stages.map((s) => `<th scope="col">${names[s] || s}</th>`).join("")}</tr></thead><tbody>` +
      rows.map((r) => `<tr><th scope="row">${r.turn}</th>${d.stages.map((s) => {
        const v = r.timings[s];
        const over = s.startsWith("end_of_speech") && v > 1500;
        return `<td${over ? ' class="over"' : ""}>${num(v)}${over ? " <span class=\"vh\">over the 1.5 s budget</span>" : ""}</td>`;
      }).join("")}</tr>`).join("") + `</tbody>`;
  }

  // ---- views: the live desk (#/) and the call log (#/calls, #/calls/<id>) ------------
  let logLoaded = false;
  function route(ev) {
    const m = REPLAY ? null : location.hash.match(/^#\/calls(?:\/(.+))?$/);
    const calls = REPLAY ? REPLAY.view === "calls" : !!m;  // a replay page is one view, and one call, by itself
    $("view-live").hidden = calls;
    $("view-calls").hidden = !calls;
    $(calls ? "nav-calls" : "nav-live").setAttribute("aria-current", "page");
    $(calls ? "nav-live" : "nav-calls").removeAttribute("aria-current");
    if (!calls) return;
    if (!logLoaded) { logLoaded = true; loadCalls(); }
    const id = REPLAY ? REPLAY.open || null : m[1] ? decodeURIComponent(m[1]) : null;
    $("view-calls").classList.toggle("has-open", !!id);
    if (id) showCall(id, !!ev);
    else {
      openId = null;
      markOpen();
      if (!REPLAY) $("call-detail").innerHTML = `<p class="hint">Pick a call to read its transcript: what was said, what the caller heard, each barge-in and read-back, and how long every stage took.</p>`;
    }
  }

  // ---- a replay's On air view: the desk as it stood when the recorded call ended -------------
  function showOnAir(d) {
    const s = d.summary;
    $("call-id").textContent = d.call.id;
    $("line-state").textContent = `ended: ${d.call.how_it_ended}`;
    const log = $("log");
    log.innerHTML = "";
    for (const r of d.rows) log.appendChild(r.who === "caller" ? callerRow(r) : agentRowFrom(r));
    const timed = d.rows.filter((r) => r.who === "agent" && r.timings && r.timings.end_of_speech_to_first_audio_heard != null);
    if (timed.length) {
      $("ttfa").textContent = `${num(timed[timed.length - 1].timings.end_of_speech_to_first_audio_heard)} ms`;
      $("ttfa-p50").textContent = `median this call ${num(s.first_audio_ms.median)} ms`;
    }
    const pauses = d.rows.flatMap((r) => r.barge_ins || []).filter((b) => b.pause_ms != null).map((b) => b.pause_ms);
    if (pauses.length) {
      $("its").textContent = `${num(pauses[pauses.length - 1])} ms`;
      $("its-p50").textContent = `median this call ${num(s.barge_ins.pause_median_ms)} ms`;
    }
    const caller = d.rows.filter((r) => r.who === "caller" && !r.no_words).pop();
    if (caller) $("stt-text").querySelector(".settled").textContent = caller.text;
    const agent = d.rows.filter((r) => r.who === "agent" && r.text).pop();
    if (agent) {
      const said = agent.interrupted && agent.heard != null ? agent.heard : agent.text;
      $("agent-text").textContent = agent.text;
      $("tts-text").textContent = (said.match(/[^.?!]+[.?!]*\s*$/) || [said])[0].trim();
      $("play-text").textContent = agent.interrupted ? "stopped: the rest of the answer was dropped" : "played to the end";
    }
  }
  function refreshCalls() {
    if (logLoaded) loadCalls();
    else getJSON("/api/calls?limit=1").then(({ total }) => { $("calls-total").textContent = total ? `(${total.toLocaleString("en-US")})` : ""; }).catch(() => {});
  }
  refreshCalls();

  $("start").addEventListener("click", () => startCall(true).catch((e) => {
    notice(`The call could not start (${e.message}).`);
    hangup(false);
  }));
  let lastTyping = 0;
  $("typed-text").addEventListener("input", () => {
    const now = performance.now();
    if (now - lastTyping > 2000) { lastTyping = now; send({ type: "typing" }); }  // still there: no "Are you still there?" while typing
  });
  $("hangup").addEventListener("click", () => hangup(true));
  $("typed").addEventListener("submit", (e) => {
    e.preventDefault();
    const text = $("typed-text").value.trim();
    if (!text) return;
    if (send({ type: "typed", text })) $("typed-text").value = "";
    else notSent("Your text is still in the box.");  // never emptied the box on a message that did not go
  });
  $("calls-more").addEventListener("click", () => loadCalls(true));
  loadConfig();
  if (REPLAY) {
    micState("off: a replay plays back a recorded call, and the microphone is not used");
    $("call-id").textContent = "none: a replay";
    $("line-state").textContent = "not live";
    if (REPLAY.onair) showOnAir(REPLAY.transcripts[REPLAY.onair]);
  } else {
    if (!micUsable()) { micState("not available: the page is not a secure context"); notice(insecureNote(), [["Call by typing", () => startCall(false)]]); }
    addEventListener("hashchange", route);
    if (PUBLIC) {
      $("log").firstElementChild.innerHTML = "No call on the line. Press <b>Start a call</b> and allow the microphone (or call by typing), " +
        "then say “Where is my order? It's 4471.”, answer the read-back with “yes”, and talk over the answer to cut it off. " +
        "Ask for a person at any time. Or book: “A chair fitting on March 20 at 2 pm under Ann Lee”, then ask to move it, " +
        "which no tool here can do, and watch the claim that it is done blocked. The shop is invented: its orders are 4471, " +
        "4472, 5180 and 6203, its bookings are under Priya Shah on March 12 and Tom Okafor on March 14, its diary takes " +
        "bookings from March 12 to March 21, and its help articles cover returns, damage and delivery.";
      $("nav-calls").firstChild.textContent = "Your calls ";
      $("calls-title").textContent = "Your calls";
      lineState().then((s) => { if (s && s.busy) showBusy(s.wait_s); });
    }
  }
  route();
})();
