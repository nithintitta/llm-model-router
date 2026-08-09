# llm-model-router — Detailed Guide

OpenAI-compatible router that chains a vision model into a text model so a
text-only LLM can answer about images.

---

## Table of contents

1. [How it works](#1-how-it-works)
2. [Endpoints](#2-endpoints)
3. [Configuration](#3-configuration)
4. [Run with Python](#4-run-with-python)
5. [Run with Docker](#5-run-with-docker)
6. [Run on Kubernetes (k3s/k8s)](#6-run-on-kubernetes)
7. [Client setup (OpenAI-compatible)](#7-client-setup)
8. [Vision routing details](#8-vision-routing-details)
9. [Troubleshooting](#9-troubleshooting)

---

## 1. How it works

Router logic on `POST /v1/chat/completions`:

- Determine whether the **current turn** (trailing run of user messages) contains
  an image part.
- **No image** → forward the payload (minus any stray image parts) to the text
  backend with `tools` intact.
- **Image present** → run the chain:
  - **Stage 1:** send the image(s) + the user's question to the vision model.
    The vision model returns a detailed **textual analysis** (transcription,
    layout, content) guided by `VISION_PROMPT`.
  - **Stage 2:** rebuild the payload with all images stripped and the analysis
    injected as a `system` message; forward to the text backend with `tools`
    intact. The text backend reasons and returns the final answer.

The client always receives the **text model's** answer for image turns.

If stage 1 fails, the router degrades to forwarding the image directly to the
vision model so the turn still produces a useful response.

---

## 2. Endpoints

| Method | Path | Auth | Description |
|---|---|---|---|
| `GET`  | `/v1/models` | Required | Lists text, vision, and multimodal aliases |
| `POST` | `/v1/chat/completions` | Required | OpenAI Chat Completions (stream + non-stream) |
| `POST` | `/v1/responses` | Required | Best-effort Responses API (maps to chat path) |
| `GET`  | `/health` | **None** | Liveness/readiness for probes |

Auth header: `Authorization: Bearer <ROUTER_API_KEY>`.

---

## 3. Configuration

All runtime settings come from environment variables (see `.env.example`).
Copies can live in: a `.env` file (Docker/Python), or a ConfigMap + Secret
(Kubernetes).

| Variable | Default | Purpose |
|---|---|---|
| `ROUTER_HOST` | `0.0.0.0` | Listen address |
| `ROUTER_PORT` | `8640` | Listen port |
| `ROUTER_API_KEY` | *(required)* | Bearer token; exempts `/health` |
| `ROUTER_MAX_BODY_MB` | `100` | Max request body (MB); vision payloads are large |
| `TEXT_BASE_URL` | *(required)* | Text backend base URL, e.g. `http://host:8000/v1` |
| `TEXT_MODEL` | `your-text-model` | Text model id, e.g. `deepseek-ai/...` |
| `VISION_BASE_URL` | *(required)* | Vision backend base URL, e.g. `http://host:11434/v1` |
| `VISION_MODEL` | `your-vision-model` | Vision model id, e.g. `qwen2.5vl` |
| `VISION_NUM_CTX` | `32768` | Context window (tokens) for the vision model |
| `VISION_MAX_ANALYSIS_TOKENS` | `1500` | Max tokens for the vision analysis |
| `VISION_PROMPT` | *(built-in)* | Instruction given to the vision model |
| `UPSTREAM_TIMEOUT_S` | `1200` | Upstream request timeout (seconds) |

`TEXT_BASE_URL` and `VISION_BASE_URL` are required; the router refuses to start
without them.

---

## 4. Run with Python

```bash
cp .env.example .env          # edit: set TEXT_*/VISION_* and ROUTER_API_KEY
set -a; source .env; set +a   # or export the vars your shell

python3 -m venv .venv
. .venv/bin/activate
pip install aiohttp
python modal_router.py
```

Test:

```bash
curl -s http://localhost:8640/health
curl -s -H "Authorization: Bearer $ROUTER_API_KEY" http://localhost:8640/v1/models
```

---

## 5. Run with Docker

```bash
cp .env.example .env
# edit .env
docker compose up -d --build
curl -s http://localhost:8640/health
```

`docker-compose.yml` mounts `./modal_router.py` read-only and reads `.env`.

---

## 6. Run on Kubernetes (k3s/k8s)

The deployment is deliberately minimal and isolated: a single stateless pod,
`python:3.12-bookworm`, installs `aiohttp` at startup, runs the script from a
ConfigMap, and has **no** cluster API token, PVC, or mounts other than the
read-only script.

```bash
# 1. secrets (do not commit real ones)
cp manifests/secret.example.yaml manifests/secret.yaml
#    set ROUTER_API_KEY to a strong base64 token:
#    echo -n 'your-random-token' | base64

# 2. point at your backends
vi manifests/configmap-config.yaml    # TEXT_BASE_URL, VISION_BASE_URL, models

# 3. deploy
./scripts/deploy.sh

# 4. status
kubectl get pods,svc -n llm-modal-router
```

Expose it:

- **In-cluster consumers:** the Service is `ClusterIP` by default; use the DNS
  name `llm-modal-router.llm-modal-router.svc`.
- **LAN access:** edit `manifests/service.yaml` → `type: LoadBalancer`, set a
  `loadBalancerIP` inside your MetalLB address pool, and uncomment the pool
  annotation. Workers will then reach `http://<vip>:8640/v1`.

Tear down:

```bash
./scripts/uninstall.sh
```

---

## 7. Client setup

Point any OpenAI-compatible client at:

```
Base URL: http://<host>:8640/v1
API Key : <ROUTER_API_KEY>
```

The router ignores the client's `model` field and routes by content, so the
model id you select is cosmetic. If your client (e.g. GitHub Copilot in VS Code)
only sends images to *known* multimodal model ids, select one of the advertised
aliases — `gpt-4o`, `gpt-4o-mini`, `gpt-4-vision-preview` — so it sends real
image bytes.

### Sample: text request

```bash
curl -s http://<host>:8640/v1/chat/completions \
  -H "Authorization: Bearer $ROUTER_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"messages":[{"role":"user","content":"Hello"}]}'
```

### Sample: image request (routes to the chain)

```json
{
  "messages": [{
    "role": "user",
    "content": [
      {"type": "text", "text": "What does this show?"},
      {"type": "image_url", "image_url": {"url": "data:image/png;base64,<...>"}}
    ]
  }]
}
```

---

## 8. Vision routing details

- **"Current turn"** = the trailing run of consecutive `user` messages. Clients
  like GitHub Copilot send a pasted image and typed question as two separate
  user messages; both are treated as the current turn.
- Detection covers list image parts (`image_url` / `input_image`) and plain
  string `data:image/...` content.
- The text backend **never** receives a raw image: all image parts are stripped
  before any text-backend request, so it cannot 400 with
  `not a multimodal model`.
- Historical images from earlier turns do **not** re-trigger the (slow) vision
  stage on a later text-only turn.

---

## 9. Troubleshooting

- **`401 unauthorized` on `/v1/*`** — missing/wrong `ROUTER_API_KEY`.
- **`invalid JSON body`** — request body too large for `ROUTER_MAX_BODY_MB`, or
  not valid JSON. Raise the body limit for image payloads.
- **`not a multimodal model`** — a raw image reached a text backend. Should not
  happen; confirm you're running the current `modal_router.py` (all text-bound
  payloads are stripped).
- **`exceeds context size`** — raise `VISION_NUM_CTX` (Ollama default is 4096).
- **Client shows `[Image N]` placeholders** — the client isn't sending the image
  bytes. Select a multimodal alias in the client.
- **Image turns are slow** — the chain adds vision + reasoning latency. Lower
  `VISION_MAX_ANALYSIS_TOKENS` or use a faster vision backend.

---

## Security

- No hosts, IPs, passwords or tokens in the repository — everything is runtime
  configuration (`.env` / ConfigMap / Secret).
- Kubernetes manifest sets `automountServiceAccountToken: false` and uses no PVC.
- The router only makes outbound HTTP calls to the two configured backends.

## License

MIT
