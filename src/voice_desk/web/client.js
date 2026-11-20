// The call console: the browser is the phone. It sends microphone frames, plays the agent's audio,
// tells the server what has been played, and shows every stage as it happens.
(() => {
  "use strict";
  const $ = (id) => document.getElementById(id);
  const reduced = matchMedia("(prefers-reduced-motion: reduce)").matches;
  let ws = null, ctx = null, mic = null, node = null, analyser = null;
  let scheduled = [];   // {id, rate, samples, buffer, source, start, offset, playingSent, done}
  let paused = false, nextTime = 0, t0 = 0;
  const ttfa = [], its = [];
  let currentAgentRow = null, lastBargeAt = null;

  const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
  const clock = () => (((performance.now() - t0) / 1000) | 0);
  const mmss = () => { const s = clock(); return `${String((s / 60) | 0).padStart(2, "0")}:${String(s % 60).padStart(2, "0")}`; };
  const median = (xs) => { const s = [...xs].sort((a, b) => a - b); return s.length ? s[(s.length - 1) >> 1] : null; };
  const send = (obj) => ws && ws.readyState === 1 && ws.send(JSON.stringify(obj));
  const lamp = (on) => $("lamp").classList.toggle("on", on);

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
  function timingBar(li, stages) {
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
    li.querySelector(".what").append(bar, legend);
  }

  // ---- messages from the server ---------------------------------------------
  function onMessage(ev) {
    if (typeof ev.data !== "string") return playChunk(ev.data);
    const m = JSON.parse(ev.data);
    switch (m.type) {
      case "call":
        $("call-id").textContent = m.id;
        $("agent-text").textContent = `engines: ${Object.values(m.engines).join(", ")}`;
        break;
      case "partial":
        $("stt-text").querySelector(".settled").textContent = m.settled ? m.settled + " " : "";
        $("stt-text").querySelector(".unsettled").textContent = m.text.slice(m.settled.length).trim();
        $("line-state").textContent = "caller speaking";
        break;
      case "final":
        $("stt-text").querySelector(".settled").textContent = m.text;
        $("stt-text").querySelector(".unsettled").textContent = "";
        row("caller", esc(m.text) + (m.typed ? `<span class="tag">typed</span>` : ""));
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
        loadCallTimings();
        break;
      case "end":
        $("line-state").textContent = `ended: ${m.how}`;
        lamp(false);
        hangup(false);
        refreshCalls();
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

  // ---- the microphone ------------------------------------------------------------
  async function startCall() {
    $("start").disabled = true;
    t0 = performance.now();
    $("log").innerHTML = "";
    ctx = new AudioContext();
    let stream;
    try {
      stream = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: "all", noiseSuppression: true, autoGainControl: true, channelCount: 1 } });
    } catch (_) {
      stream = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true, channelCount: 1 } });
    }
    const ec = stream.getAudioTracks()[0].getSettings().echoCancellation;
    $("echo-note").textContent = `echo cancellation: ${ec}${ec === "all" ? "" : " (the agent's own voice may reach the microphone; use headphones if it interrupts itself)"}`;
    await ctx.audioWorklet.addModule("/static/capture-worklet.js");
    mic = ctx.createMediaStreamSource(stream);
    node = new AudioWorkletNode(ctx, "capture");
    analyser = ctx.createAnalyser();
    analyser.fftSize = 1024;
    mic.connect(node);
    mic.connect(analyser);
    ws = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws`);
    ws.binaryType = "arraybuffer";
    ws.onmessage = onMessage;
    ws.onclose = () => hangup(false);
    node.port.onmessage = (e) => { if (ws.readyState === 1) ws.send(e.data); };
    $("hangup").disabled = false;
    $("typed-text").disabled = false;
    $("typed-send").disabled = false;
    meter();
  }
  function hangup(tell = true) {
    if (tell) send({ type: "hangup" });
    if (ws) { ws.onclose = null; try { ws.close(); } catch (_) {} ws = null; }
    if (mic) { mic.mediaStream.getTracks().forEach((t) => t.stop()); mic = null; }
    if (ctx) { ctx.close(); ctx = null; }
    scheduled = [];
    $("start").disabled = false;
    $("hangup").disabled = true;
    $("typed-text").disabled = true;
    $("typed-send").disabled = true;
    $("vad-text").textContent = "mic off";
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
  async function loadCallTimings() {
    const id = $("call-id").textContent;
    try {
      const data = await (await fetch(`/api/calls/${id}`)).json();
      const byTurn = {};
      for (const t of data.timings) (byTurn[t.turn] ||= {})[t.stage] = t.ms;
      const turns = Object.keys(byTurn).map(Number).filter((n) => n > 0).sort((a, b) => a - b);
      const last = byTurn[turns[turns.length - 1]];
      if (last) {
        const e2e = last.end_of_speech_to_first_audio_heard ?? last.end_of_speech_to_first_audio_sent;
        if (e2e != null && ttfa.length < turns.length) ttfa.push(e2e);
        $("ttfa").textContent = e2e != null ? `${Math.round(e2e).toLocaleString("en-US")} ms` : "—";
        $("ttfa-p50").textContent = ttfa.length ? `median this call ${Math.round(median(ttfa)).toLocaleString("en-US")} ms` : "";
        const rows = [...document.querySelectorAll(".row.agent")];
        const r = rows[rows.length - 1];
        if (r && !r.querySelector(".bar")) timingBar(r, last);
      }
      const pauses = data.events.filter((e) => e.kind === "barge_in_pause").map((e) => JSON.parse(e.detail).ms);
      if (pauses.length) {
        its.splice(0, its.length, ...pauses);
        $("its").textContent = `${Math.round(pauses[pauses.length - 1])} ms`;
        $("its-p50").textContent = `median this call ${Math.round(median(pauses))} ms`;
      }
    } catch (_) { /* the call may not be stored yet */ }
  }
  async function refreshCalls() {
    const calls = await (await fetch("/api/calls")).json();
    $("call-list").innerHTML = calls.slice(0, 50).map((c) =>
      `<li><button type="button" data-id="${esc(c.id)}"><span>${esc(c.id)}</span><span class="label">${esc(c.how_it_ended || "in progress")}</span></button></li>`).join("");
  }
  async function showCall(id) {
    document.querySelectorAll("#call-list button").forEach((b) => b.setAttribute("aria-current", String(b.dataset.id === id)));
    const d = await (await fetch(`/api/calls/${id}`)).json();
    const stages = ["endpoint_wait", "asr_final", "llm_first_text", "tts_first_audio", "end_of_speech_to_first_audio_sent", "end_of_speech_to_first_audio_heard"];
    const names = ["end of turn", "transcript", "model", "speech", "first audio sent", "first audio heard"];
    const byTurn = {};
    for (const t of d.timings) (byTurn[t.turn] ||= {})[t.stage] = t.ms;
    const fmt = (x) => x == null ? "—" : Math.round(x).toLocaleString("en-US");
    $("call-detail").innerHTML = `<p class="label">${esc(d.call.how_it_ended || "in progress")} · engines ${esc(Object.values(JSON.parse(d.call.engines || "{}")).join(", "))}</p>` +
      `<table><thead><tr><th>Turn</th><th>Caller</th><th>Agent (heard)</th>${names.map((n) => `<th>${n} ms</th>`).join("")}</tr></thead><tbody>` +
      d.turns.filter((t) => t.turn > 0).map((t) => `<tr><td>${t.turn}</td><td class="text">${esc(t.caller_text || "")}</td>` +
        `<td class="text">${esc(t.interrupted ? (t.heard_text || "") + " ✂" : (t.agent_text || ""))}</td>` +
        stages.map((s) => `<td>${fmt((byTurn[t.turn] || {})[s])}</td>`).join("") + `</tr>`).join("") + `</tbody></table>`;
  }

  $("start").addEventListener("click", () => startCall().catch((e) => { $("echo-note").textContent = `could not start: ${e.message}`; $("start").disabled = false; }));
  $("hangup").addEventListener("click", () => hangup(true));
  $("typed").addEventListener("submit", (e) => {
    e.preventDefault();
    const text = $("typed-text").value.trim();
    if (text) { send({ type: "typed", text }); $("typed-text").value = ""; }
  });
  $("call-list").addEventListener("click", (e) => { const b = e.target.closest("button[data-id]"); if (b) showCall(b.dataset.id); });
  refreshCalls();
})();
