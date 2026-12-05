# Vendored copy of agentllm

One interface over Anthropic, OpenAI, Gemini and OpenRouter, plus a scripted model for tests.
Copied from agentllm commit `8a41dfc`; on 2026-12-01 `__init__.py`, `datatypes.py`, `prices.py`, `prices.json`,
`factory.py`, `openai_llm.py` and `README.md` were copied again from `244e241`, which adds the `local:` and `compat:`
providers (any OpenAI-compatible server: Ollama, LM Studio, llama.cpp, vLLM, a gateway) and `Usage.billing`. Edit it
there and re-copy, so every project stays the same.

## Local changes (voice-desk)

- 2026-11-30: a stream closed part-way (the caller cut in) now returns what it had used so far, when known:
  `cancelled_response(..., usage=)` and `anthropic_llm._partial_usage` (input from `message_start`, output estimated
  from the text received), marked `extra["usage_estimated"]`. Public mode counts every request against the
  visitor's spending cap, so a cut-off reply cannot be free. To be sent back to agentllm.
