// The call console without a browser: the real console.html's element ids and their starting state, the real client.js
// run in a Node vm, and fakes for the browser pieces it uses (WebSocket, AudioContext, getUserMedia, timers, fetch).
// Just enough for what the tests need; no dependencies. Run by tests/test_web_client.py, or `node --test tests/web_client/*.test.mjs`.
import { readFileSync } from "node:fs";
import vm from "node:vm";

const WEB = new URL("../../src/voice_desk/web/", import.meta.url);
const HTML = readFileSync(new URL("console.html", WEB), "utf8");
const CLIENT = readFileSync(new URL("client.js", WEB), "utf8");

const flag = (attrs, name) => new RegExp(`(^|\\s)${name}(\\s|=|$)`).test(attrs.replace(/"[^"]*"/g, '""'));

export class El {
  constructor(attrs = "") {
    this.disabled = flag(attrs, "disabled");
    this.hidden = flag(attrs, "hidden");
    this.textContent = "";
    this.value = "";
    this.maxLength = -1;
    this.className = "";
    this.dataset = {};
    this.style = {};
    this.children = [];
    this.listeners = {};
    this.classes = new Set();
    this.attributes = {};
    this._html = "";
    this._found = {};
    this.classList = {
      toggle: (c, on) => { if (on === undefined ? !this.classes.has(c) : on) this.classes.add(c); else this.classes.delete(c); },
      add: (c) => this.classes.add(c),
      remove: (c) => this.classes.delete(c),
      contains: (c) => this.classes.has(c),
    };
  }
  get innerHTML() { return this._html; }
  set innerHTML(v) { this._html = v; if (v === "") this.children = []; }
  get firstElementChild() { return this._found.first ||= new El(); }
  get firstChild() { return this.firstElementChild; }
  querySelector(sel) { return this._found[sel] ||= new El(); }
  querySelectorAll() { return []; }
  appendChild(c) { this.children.push(c); return c; }
  append(...cs) { this.children.push(...cs); }
  after() {}
  scrollIntoView() {}
  setAttribute(k, v) { this.attributes[k] = v; }
  removeAttribute(k) { delete this.attributes[k]; }
  addEventListener(type, fn) { (this.listeners[type] ||= []).push(fn); }
  dispatch(type, ev = {}) {
    return (this.listeners[type] || []).map((fn) => fn({ preventDefault() {}, target: this, ...ev }));
  }
  focus() { if (!this.disabled) this.document.activeElement = this; }
}

// What a browser does when a page opens a socket: it is CONNECTING until the server answers, and send() then throws.
// One class per page, so the sockets of one test never reach another's.
function webSocketClass() {
  return class FakeWebSocket {
    static OPEN = 1;
    static all = [];
    constructor(url) {
      this.url = url;
      this.readyState = 0;
      this.sent = [];
      this.closedByPage = false;
      FakeWebSocket.all.push(this);
    }
    send(data) {
      if (this.readyState === 0) throw Object.assign(new Error("send() while CONNECTING"), { name: "InvalidStateError" });
      if (this.readyState === 1) this.sent.push(data);
    }
    close() { this.readyState = 3; this.closedByPage = true; }
    // ---- the server's side, for the tests
    open() { this.readyState = 1; if (this.onopen) this.onopen({}); }
    says(obj) { this.onmessage({ data: JSON.stringify(obj) }); }
    closes() { this.readyState = 3; if (this.onclose) this.onclose({}); }  // the server hangs up, or a socket fails before it ever opened
    get messages() { return this.sent.filter((d) => typeof d === "string").map((d) => JSON.parse(d)); }
  };
}

export const CONFIG = {
  engines: { standin: true, stages: [{ kind: "asr", name: "scripted", label: "scripted" }] },
  agent: { standin: true, label: "rule-based stand-in" },
  notes: [],
};
export const PUBLIC_CONFIG = {
  ...CONFIG,
  public: {
    limits: { max_call_s: 180, calls_per_hour: 6, cap_usd: 0.5, max_cap_usd: 2, max_typed_chars: 300 },
    models: [{ id: "m1", label: "Model One", default: true, estimate_usd: { short_call: 0.01, full_call: 0.1 } }],
    estimate_basis: "a test",
  },
};

function fakeClock() {
  let now = 0, seq = 0;
  const timers = new Map();
  return {
    now: () => now,
    setTimeout: (fn, ms = 0) => { timers.set(++seq, { at: now + ms, fn }); return seq; },
    setInterval: (fn, ms) => { timers.set(++seq, { at: now + ms, fn, every: ms }); return seq; },
    clear: (id) => { timers.delete(id); },
    advance(ms) {
      const end = now + ms;
      for (;;) {
        let next = null;
        for (const [id, t] of timers) if (t.at <= end && (!next || t.at < next[1].at)) next = [id, t];
        if (!next) break;
        const [id, t] = next;
        now = Math.max(now, t.at);
        if (t.every) t.at += t.every; else timers.delete(id);
        t.fn();
      }
      now = end;
    },
  };
}

// Open the page. `mode`: "public" is the hosted desk (PUBLIC_MODE=1). `secure: false` is a page that may not use the
// microphone (the way to the typed call); `mic: "denied"` is a visitor who refuses it.
export async function loadPage({ mode = "local", secure = true, mic = "ok" } = {}) {
  const ids = {};
  const document = {
    activeElement: null,
    documentElement: { dataset: mode === "public" ? { mode: "public" } : {} },
    keys: [],
    getElementById(id) {
      if (id === "replay-data") return null;  // only a replay page (recorded calls, no server) has it
      if (!ids[id]) throw new Error(`console.html has no element with id="${id}"`);
      return ids[id];
    },
    createElement() { const e = new El(); e.document = document; return e; },
    querySelector(sel) {
      if (sel === 'input[name="agent"]:checked') return { value: "standin" };
      return new El();
    },
    querySelectorAll(sel) { return sel === ".keys button" ? document.keys : []; },
  };
  for (const [, , attrs] of HTML.matchAll(/<(\w+)\b([^>]*)>/g)) {
    const id = attrs.match(/\sid="([^"]+)"/);
    const key = attrs.match(/\sdata-key="([^"]+)"/);
    if (!id && !key) continue;
    const e = new El(attrs);
    e.document = document;
    if (id) ids[id[1]] = e;
    if (key) { e.dataset.key = key[1]; document.keys.push(e); }
  }

  if (mode === "public") ids["live-agent"] = new El();  // in the band the hosted desk's server adds to the page (server.live_page)
  const clock = fakeClock();
  const FakeWebSocket = webSocketClass();
  const contexts = [], nodes = [];
  class FakeAudioContext {
    constructor() {
      this.currentTime = 0;
      this.destination = {};
      this.closed = false;
      this.audioWorklet = { addModule: async () => {} };
      contexts.push(this);
    }
    createMediaStreamSource(stream) { return { connect() {}, mediaStream: stream }; }
    createAnalyser() { return { fftSize: 0, getFloatTimeDomainData() {}, connect() {} }; }
    createGain() { return { gain: {}, connect() {} }; }
    createOscillator() { return { frequency: {}, connect() {}, start() {}, stop() {} }; }
    close() { this.closed = true; }
  }
  class FakeWorkletNode {
    constructor() { this.port = { onmessage: null }; nodes.push(this); }
  }
  const stream = {
    getAudioTracks: () => [{ getSettings: () => ({ echoCancellation: "all" }) }],
    getTracks: () => [{ stop() {} }],
  };
  const answer = (body, status = 200) => ({ status, ok: status < 400, headers: { get: () => "0" }, json: async () => body });
  const fetch = async (url) => {
    if (url.startsWith("/api/config")) return answer(mode === "public" ? PUBLIC_CONFIG : CONFIG);
    if (url.startsWith("/api/calls")) return answer([]);
    if (url.startsWith("/api/line")) return answer({ busy: false, wait_s: 0 });
    return answer({}, 404);
  };
  const sandbox = {
    document,
    navigator: { mediaDevices: { getUserMedia: async () => {
      if (mic === "denied") throw Object.assign(new Error("denied"), { name: "NotAllowedError" });
      return stream;
    } } },
    location: { protocol: "http:", host: "127.0.0.1:8030", hostname: "127.0.0.1", port: "8030", hash: "" },
    matchMedia: () => ({ matches: false }),
    performance: { now: clock.now },
    setTimeout: clock.setTimeout, setInterval: clock.setInterval, clearInterval: clock.clear, clearTimeout: clock.clear,
    requestAnimationFrame() {},
    addEventListener() {},
    fetch, WebSocket: FakeWebSocket, AudioContext: FakeAudioContext, AudioWorkletNode: FakeWorkletNode,
    isSecureContext: secure, console, URL,
  };
  sandbox.window = sandbox;
  vm.runInContext(CLIENT, vm.createContext(sandbox), { filename: "client.js" });

  const settle = () => new Promise((resolve) => setImmediate(resolve));  // every pending promise of the page runs first
  await settle();
  const page = {
    document, clock, settle, contexts, nodes,
    el: (id) => document.getElementById(id),
    keys: () => document.keys,
    ws() {
      const w = FakeWebSocket.all.at(-1);
      if (!w) throw new Error("the page has not opened a socket");
      return w;
    },
    sockets: () => FakeWebSocket.all.length,
    // what the visitor sees as the notice, or null when none is showing
    notice() { return page.el("notice").hidden ? null : page.el("notice-text").textContent; },
    async start() { page.el("start").dispatch("click"); await settle(); },
    async callByTyping() {
      const button = page.el("notice-actions").children.find((b) => b.textContent === "Call by typing");
      if (!button) throw new Error("the page offered no Call by typing button");
      button.dispatch("click");
      await settle();
    },
    // the server accepts the socket and says the line is the caller's
    answer(id = "abc123") { const w = page.ws(); w.open(); w.says({ type: "call", id }); },
    press: (...keys) => { for (const k of keys) document.keys.find((b) => b.dataset.key === k).dispatch("click"); },
    type(text) { page.el("typed-text").value = text; },
    submit() { page.el("typed").dispatch("submit"); },
  };
  return page;
}
