// Turns the microphone into 512-sample frames of 16-bit PCM at 16 kHz, the size Silero VAD takes.
class Capture extends AudioWorkletProcessor {
  constructor() {
    super();
    this.ratio = sampleRate / 16000;
    this.pos = 0;       // position in the input stream, in input samples
    this.frame = new Int16Array(512);
    this.n = 0;
    this.prev = 0;
  }
  process(inputs) {
    const input = inputs[0] && inputs[0][0];
    if (!input) return true;
    // Linear interpolation from the device rate down to 16 kHz.
    for (let i = 0; i < input.length; i++) {
      const cur = input[i];
      while (this.pos <= 1) {
        const v = this.prev + (cur - this.prev) * this.pos;
        this.frame[this.n++] = Math.max(-32768, Math.min(32767, Math.round(v * 32767)));
        if (this.n === 512) {
          this.port.postMessage(this.frame.buffer, [this.frame.buffer]);
          this.frame = new Int16Array(512);
          this.n = 0;
        }
        this.pos += this.ratio;
      }
      this.pos -= 1;
      this.prev = cur;
    }
    return true;
  }
}
registerProcessor("capture", Capture);
