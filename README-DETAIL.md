# llm-model-router — Detailed Walkthrough

OpenAI-compatible router that chains a vision model into a text model so a
text-only LLM (e.g. a vLLM/Ollama-served model that cannot read images) can
answer about images.

---

## 1. How it works

Every `POST /v1/chat/completions` is inspected. Two routing branches:

| Current turn | Route |
|--------------|-------|
| Text only | Forward straight to the **text backend** (tools/reasoning, fast). |
| Contains an image | **Vision chain:** stage 1 the **vision model** (Ollama `qwen2.5vl`) converts the image to a detailed textual analysis; stage 2 the **text backend** is called with that analysis + your task (+ tools) and returns the final answer. |

Because the client (e.g. VS Code Copilot) re-sends the full conversation —
including past images — on every turn, the router chains **only when the current
turn** (trailing user messages) carries an image. Historical images are stripped,
not re-analyzed, so text-only turns stay fast.

The image is never sent raw to the text backend (it would 400 "not a multimodal
model"). Instead it is replaced by a placeholder that points the text backend at
the injected vision analysis.

### Endpoints
```
GET  /v1/models                       # advertised models (discovery only)
POST /v1/chat/completions             # main; stream + non-stream, tools passthrough
POST /v1/responses                    # best-effort (images not chained here)
GET  /health                          # liveness/readiness (no auth)
```
Authentication: every route except `/health` requires
`Authorization: Bearer <ROUTER_API_KEY>`.

---

## 2. Backends

You need **two** OpenAI-compatible endpoints:

### Text backend (the "thinker")
Any vLLM / Ollama / OpenAI-compatible `/chat/completions` API serving **text-only**
models. Examples:
- **vLLM** serving any model id:
  ```
  TEXT_BASE_URL=http://your-vllm-host:8000/v1
  TEXT_MODEL=your-vllm-model-id
  ```
- **Ollama** (its `/v1` is OpenAI-compatible):
  ```
  TEXT_BASE_URL=http://your-ollama-host:11434/v1
  TEXT_MODEL=qwen3:8b
  ```

### Vision backend
An **Ollama** instance serving a **vision** model (e.g. `qwen2.5vl`):
```
VISION_BASE_URL=http://your-ollama-host:11434/v1
VISION_MODEL=qwen2.5vl:32k
```

> Both backends can be the **same** Ollama — one serves text models, the other
> vision models — just set the two env variables accordingly.

---

## 3. Configuration

Copy `.env.example` to `.env` and fill it in. All runtime settings are read from
environment variables (single source of truth). The router refuses to start if
`TEXT_BASE_URL` or `VISION_BASE_URL` are unset.

---

## 4. Standing up Ollama

### 4a. Docker (simplest)

**Single instance:**
```bash
docker compose -f ollama/docker/docker-compose.single.yml up -d
docker exec -it ollama-ollama-1 ollama pull qwen2.5vl:7b
```

**Three instances** (more concurrent requests; a volume is shared so models
download once):
```bash
docker compose -f ollama/docker/docker-compose.scaled.yml up -d
docker exec -it <one-container> ollama pull qwen2.5vl:7b
```
Docker Compose does not load-balance on its own; run the instances behind a TCP
proxy if you need round-robin (see the file comments).

### 4b. Kubernetes (k3s/k8s)

**Single replica** (`ollama/k3s`): set your storage class in `pvc-single.yaml`:
```bash
kubectl apply -f ollama/k3s/namespace.yaml
kubectl apply -f ollama/k3s/pvc-single.yaml
kubectl apply -f ollama/k3s/deployment-single.yaml -f ollama/k3s/service.yaml
kubectl -n ollama rollout status deploy/ollama
kubectl -n ollama exec deploy/ollama -- ollama pull qwen2.5vl:7b
```

**Scaled to 3 replicas** across 3 nodes with one shared ReadWriteMany store:
1. `kubectl apply -f ollama/k3s/namespace.yaml -f ollama/k3s/pvc-scaled.yaml`
2. (Optional) seed the RWX volume from an existing single-RWO store — copy pod in
   `ollama/k3s/README.md`.
3. `kubectl apply -f ollama/k3s/deployment-scaled.yaml -f ollama/k3s/service.yaml`
4. `kubectl -n ollama rollout status deploy/ollama` → wait for 3/3 on 3 nodes.
5. Pull models once into the shared store:
   `kubectl -n ollama exec deploy/ollama -- ollama pull qwen2.5vl:7b`

> **Gotcha:** if your deployment template has an init container that checks for a
> specific model name and pulls if missing, it can re-download on *every* replica.
> Prefer an explicit `ollama pull` (as above) or create a cheap alias so the check
> passes. Full notes in `ollama/k3s/README.md`.

For a big-context vision model (screenshots + long history), create a
32k-context tag:
```bash
kubectl -n ollama exec deploy/ollama -- ollama create qwen2.5vl:32k -f - <<'EOF'
FROM qwen2.5vl:7b
PARAMETER num_ctx 32768
EOF
```

---

## 5. Standing up the router

### 5a. Docker
```bash
docker compose up -d    # reads .env
curl http://localhost:8640/health
```

### 5b. Kubernetes
```bash
kubectl apply -f manifests/namespace.yaml
kubectl apply -f manifests/configmap-config.yaml     # edit env values first
kubectl apply -f manifests/configmap-script.yaml     # embeds modal_router.py
kubectl apply -f manifests/secret.example.yaml       # see step below
kubectl apply -f manifests/deployment.yaml -f manifests/service.yaml
```
The `secret.example.yaml` is a template — create your own `secret.yaml` with a
real base64 `ROUTER_API_KEY` and apply it (it's gitignored). The Deployment pulls
env from the ConfigMap + Secret and mounts the router script from the ConfigMap.

---

## 6. Connecting a client (VS Code Copilot example)

Point Copilot at the router via a `chat.llmProvider` entry. A ready-to-edit
sample is in [`examples/vscode-models.json`](./examples/vscode-models.json);
the management UI's **Setup** tab also renders one with the `/v1` URL
auto-filled from the host you opened the page on:
```jsonc
// paste under "chat.llmProvider" in your VS Code settings.json
[
  {
    "name": "local llms",
    "vendor": "customendpoint",
    "apiType": "chat-completions",
    "apiKey": "${input:routerKey}",           // your router API key
    "models": [
      {
        "id": "gpt-4o",
        "name": "nexus",                       // display name only
        "url": "http://<router-host>:8640/v1",
        "toolCalling": true,
        "vision": true
      }
    ]
  }
]
```
Use a vision-friendly model id such as `gpt-4o` so Copilot enables **image paste**
(it only enables paste for curated multimodal ids). The router ignores the model
id and routes by content.

---

## 7. Troubleshooting

- **Text-only model replies "I can't see the image" even after fixing:** start a
  fresh conversation; DeepSeek/any text model echoes its own prior refusals from
  history.
- **`400 not a multimodal model`:** the router never sends raw images to the text
  backend; if you see this, a request bypassed the router (wrong endpoint) or an
  older router version is running.
- **Slow image turns:** expected — vision analysis + text reasoning on CPU can take
  minutes. Raise `VISION_MAX_ANALYSIS_TOKENS` for detail or check the Ollama log
  line is the model cold-loading.
- **`timed out waiting for llama-server`:** an Ollama pod was unavailable (e.g.
  mid-rollout). The router falls back to direct-vision; retry.
- **Requests missing from logs:** confirm the client's base URL points at the
  *current* router pod/Service (a stale endpoint or an old deployment serves old code).
