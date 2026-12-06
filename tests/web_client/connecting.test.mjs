// While the call is connecting. The WebSocket is CONNECTING for a moment after "Start a call" (longer on the hosted desk,
// which checks the line and a visitor's key first), and send() cannot send then. The console used to enable the typed
// input, the keypad and the microphone at once, so what a visitor typed in that moment went nowhere, and the box emptied
// as if it had been sent. Now none of them is on until the server has said "call", and a failed connection says so.
import test from "node:test";
import assert from "node:assert/strict";
import { loadPage } from "./fake_page.mjs";

const typedOff = (page) => page.el("typed-text").disabled && page.el("typed-send").disabled;
const keypadOff = (page) => page.keys().every((k) => k.disabled);
const frame = (n) => new Uint8Array([n, n, n, n]).buffer;  // stands in for a block of microphone samples

// A call by typing: the visitor refuses the microphone, and the page offers "Call by typing". (Or the page is not a secure
// context, which is the other way to that button: the hosted-desk tests below use it.)
async function typedCall() {
  const page = await loadPage({ mic: "denied" });
  await page.start();
  await page.callByTyping();
  return page;
}

test("before any call, the typed input, Send and the keypad are off", async () => {
  const page = await loadPage();
  assert.ok(typedOff(page));
  assert.ok(keypadOff(page));
});

test("a call by typing: while the socket connects, the input is off and the line says connecting", async () => {
  const page = await typedCall();
  assert.equal(page.ws().readyState, 0);
  assert.ok(typedOff(page), "the typed input and Send must stay off until the line is open");
  assert.ok(keypadOff(page), "the keypad must stay off too: its digits are sent the same way");
  assert.match(page.el("line-state").textContent, /connecting/i);
  assert.equal(page.el("hangup").disabled, false, "hanging up cancels a connection that is taking long");
});

test("a call by typing: an open socket is not yet an answered call, so the input waits for the server's call message", async () => {
  const page = await typedCall();
  page.ws().open();
  assert.ok(typedOff(page));
  assert.ok(keypadOff(page));
  page.ws().says({ type: "call", id: "abc123" });
  assert.equal(page.el("typed-text").disabled, false);
  assert.equal(page.el("typed-send").disabled, false);
  assert.ok(page.keys().every((k) => !k.disabled));
  assert.equal(page.document.activeElement, page.el("typed-text"), "a typed call puts the cursor in the box when it opens");
  assert.equal(page.el("line-state").textContent, "connected");
});

test("a call by typing: what is typed once the line is open is sent, in order, and the box empties", async () => {
  const page = await typedCall();
  page.answer();
  page.type("Where is my order?");
  page.submit();
  page.type("It is 4471.");
  page.submit();
  assert.deepEqual(page.ws().messages, [
    { type: "typed", text: "Where is my order?" },
    { type: "typed", text: "It is 4471." },
  ]);
  assert.equal(page.el("typed-text").value, "");
  assert.equal(page.notice(), null);
});

test("keypad digits are not taken while connecting, go out with #, and are kept when the line has dropped", async () => {
  const page = await typedCall();
  page.press("4");
  assert.equal(page.el("keypad-entry").textContent, "", "the keys are off while connecting");
  page.answer();
  page.press("4", "4", "7", "1", "#");
  assert.deepEqual(page.ws().messages, [{ type: "keypad", digits: "4471" }]);
  assert.equal(page.el("keypad-entry").textContent, "");
  page.press("5", "1");
  page.ws().readyState = 2;  // closing: the page has not heard the close event yet
  page.press("#");
  assert.equal(page.ws().messages.length, 1);
  assert.equal(page.el("keypad-entry").textContent, "51", "the digits are still there");
  assert.match(page.notice(), /not sent/i);
});

test("on the hosted desk the hello goes first, and the input waits for the call, not for the socket", async () => {
  const page = await loadPage({ mode: "public", secure: false });
  await page.callByTyping();
  assert.ok(typedOff(page));
  page.ws().open();
  assert.deepEqual(page.ws().messages, [{ type: "hello" }], "who answers comes before anything else");
  assert.ok(typedOff(page), "the desk is still checking the line: a message now could be thrown away with a refusal");
  page.ws().says({ type: "call", id: "abc123", limits: { max_call_s: 180, max_typed_chars: 300 } });
  assert.equal(page.el("typed-text").disabled, false);
  page.type("Where is my order?");
  page.submit();
  assert.deepEqual(page.ws().messages, [{ type: "hello" }, { type: "typed", text: "Where is my order?" }]);
});

test("a refused call (the line is busy) keeps the controls off and says why", async () => {
  const page = await loadPage({ mode: "public", secure: false });
  await page.callByTyping();
  page.ws().open();
  page.ws().says({ type: "refused", why: "busy", wait_s: 30, message: "The line is busy: someone else is talking to the desk." });
  assert.ok(typedOff(page), "nothing typed now could reach a call that was refused");
  assert.ok(keypadOff(page));
  assert.match(page.notice(), /line is busy/);
  page.ws().closes();  // the server closes after refusing: the reason stays on screen
  assert.match(page.notice(), /line is busy/);
  assert.ok(typedOff(page));
  assert.equal(page.el("start").disabled, false);
});

test("a connection that fails says so, and the controls stay off", async () => {
  const page = await typedCall();
  page.ws().closes();
  assert.match(page.notice(), /could not connect/);
  assert.ok(typedOff(page));
  assert.equal(page.el("line-state").textContent, "idle", "not left saying connecting");
  assert.equal(page.el("start").disabled, false, "the visitor can try again");
});

test("a connection that never answers ends with a clear error, not a box that stays off for ever", async () => {
  const page = await typedCall();
  page.clock.advance(14_000);
  assert.equal(page.notice(), null, "still waiting");
  assert.match(page.el("line-state").textContent, /connecting/i);
  page.clock.advance(1_500);
  assert.match(page.notice(), /could not connect/);
  assert.ok(page.ws().closedByPage, "the socket that never opened is given up");
  assert.equal(page.el("line-state").textContent, "idle", "not left saying connecting");
  assert.ok(typedOff(page));
  assert.equal(page.el("start").disabled, false);
});

test("a call that answers in time does not meet the connection timeout later", async () => {
  const page = await typedCall();
  page.answer();
  page.clock.advance(60_000);
  assert.equal(page.notice(), null);
  assert.equal(page.el("typed-text").disabled, false);
});

test("text sent into a line that has just dropped is kept in the box, with a notice, not thrown away", async () => {
  const page = await typedCall();
  page.answer();
  page.ws().readyState = 2;  // closing: the page has not heard the close event yet
  page.type("Where is my order?");
  page.submit();
  assert.deepEqual(page.ws().messages, []);
  assert.equal(page.el("typed-text").value, "Where is my order?", "the text is still there to send again");
  assert.match(page.notice(), /not sent/i);
});

test("hanging up while connecting closes the socket and puts the page back; the next call connects again", async () => {
  const page = await typedCall();
  page.el("hangup").dispatch("click");
  assert.ok(page.ws().closedByPage);
  assert.equal(page.el("start").disabled, false);
  assert.equal(page.el("hangup").disabled, true);
  assert.equal(page.el("line-state").textContent, "idle");
  assert.ok(typedOff(page));
  page.clock.advance(60_000);
  assert.equal(page.notice(), null, "a call given up on must not report a late timeout");

  await page.start();  // the microphone is refused again, and "Call by typing" is offered again
  await page.callByTyping();
  assert.equal(page.sockets(), 2);
  assert.ok(typedOff(page), "the second call starts off too");
  page.answer("def456");
  assert.equal(page.el("typed-text").disabled, false);
});

test("a call with the microphone: nothing is sent, and the microphone is not called on, until the call answers", async () => {
  const page = await loadPage();
  await page.start();
  const node = page.nodes[0];
  assert.ok(node, "the capture worklet is wired");
  assert.match(page.el("setup-mic").textContent, /connecting/i, "the microphone is open here but not yet heard by the desk");
  assert.ok(typedOff(page));
  assert.ok(keypadOff(page));

  // The desk is not listening yet: frames captured now are dropped, not queued. Speech replayed late would reach the
  // desk before its greeting, and after the greeting's recording notice, and the hosted desk refuses audio ahead of real time.
  assert.doesNotThrow(() => node.port.onmessage({ data: frame(1) }));
  page.ws().open();
  assert.doesNotThrow(() => node.port.onmessage({ data: frame(2) }));
  assert.deepEqual(page.ws().sent, [], "nothing reaches a socket that has not answered the call");

  page.ws().says({ type: "call", id: "abc123" });
  assert.match(page.el("setup-mic").textContent, /^on/);
  node.port.onmessage({ data: frame(3) });
  node.port.onmessage({ data: frame(4) });
  assert.deepEqual(page.ws().sent.map((d) => [...new Uint8Array(d)][0]), [3, 4], "from then on, in order");
  assert.equal(page.el("typed-text").disabled, false, "a microphone call can still type");
});

test("a call with the microphone whose connection fails says so, and the microphone is released", async () => {
  const page = await loadPage();
  await page.start();
  page.ws().closes();
  assert.match(page.notice(), /could not connect/);
  assert.equal(page.contexts[0].closed, true);
  assert.equal(page.el("setup-mic").textContent, "off");
  assert.equal(page.el("start").disabled, false);
});
