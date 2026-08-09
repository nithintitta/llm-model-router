# llm-model-router

An OpenAI-compatible router that lets a **text-only LLM act on images** by
chaining a local vision model into the request.

- **Text-only turn** → text backend (tools, reasoning, final answer).
- **Turn with an image** → **two-stage chain**:
  1. a **vision model** (e.g. `qwen2.5vl`) analyzes and transcribes the image,
  2. that analysis + your original task (+ tools) are handed to the **text
     model** (e.g. DeepSeek), which reasons and produces the final answer.

So the vision model does recognition; the text model does the thinking — even
though it never receives a raw image.

## Why

DeepSeek-class models are strong reasoners but cannot see images. Ollama vision
models can see images but are weaker at complex reasoning/tool use. `llm-model-
router` combines them: the vision model converts the image to text, the text
model reasons over it and answers — everything through one OpenAI-compatible
`/v1/chat/completions` endpoint.

## Features

- Single `/v1` endpoint (Chat Completions + Responses, streaming + non-streaming).
- Content-based routing — the client's `model` field is ignored; routing is by
  whether the current turn contains an image.
- Handles GitHub Copilot-style payloads (image sent as its own user message).
- Never sends raw images to the text backend (prevents `not a multimodal model`
  400s).
- Advertises multimodal aliases (e.g. `gpt-4o`) so image-paste works in clients
  that only send images to known multimodal model ids.
- Bearer-token auth (all routes except `/health`).
- Fully configurable via `.env` — no hardcoded hosts, IPs, or secrets.

## Quick start

1. `cp .env.example .env` and set your text + vision backends.
2. Run: `python -m venv .venv && . .venv/bin/activate && pip install aiohttp && python modal_router.py`
   — or use Docker: `cp .env.example .env && docker compose up -d`
   — or on Kubernetes: `cp manifests/secret.example.yaml manifests/secret.yaml`, then `scripts/deploy.sh`.
3. Point your OpenAI-compatible client at `http://<host>:8640/v1` with the router API key.

See **[README-DETAIL.md](README-DETAIL.md)** for full configuration, endpoints,
deployment, and client setup.

## Architecture

```
 OpenAI client ──► llm-modal-router ──► text-only turn:  ► text backend (DeepSeek)
 (OpenAI-compat)       :8640/v1            image turn:
                   ┌───────────────┐
                   │ stage 1:       │
                   │ vision model   │──► image ──► textual analysis
                   │ (qwen2.5vl)    │
                   └───────────────┘
                                          │ analysis + task (+tools)
                                          ▼
                                        text backend (DeepSeek) → final answer
```

## Security & isolation

- Runs as its own namespace/container; does not mount your agent's data.
- `automountServiceAccountToken: false` in the k8s manifest (no cluster API access).
- Only outbound HTTP to the two configured backends.
- Stop code contains no hosts, IPs, passwords or tokens — all injected at runtime.

## License

MIT — see LICENSE.
