# llm-model-router

An OpenAI-compatible router that lets a **text-only LLM act on images** by
chaining a local vision model into the request.

- **Text-only turn** → text backend (tools, reasoning, the "thinker").
- **Turn with an image** → chain:
  **stage 1** a vision model (e.g. Ollama `qwen2.5vl`) analyzes the image into text,
  **stage 2** the text backend receives that analysis + your task (+ tools) and
  produces the **final answer**.

So a text-only model such as a vLLM-served DeepSeek (which cannot see images)
can still answer about screenshots, diagrams, code, etc.

## Highlights
- Works with VS Code Copilot Chat (`chat.llmProvider` custom endpoint:
  chat-completions, image paste, tool-calling).
- OpenAI-compatible: `GET /v1/models`, `POST /v1/chat/completions` (stream + non-stream), `POST /v1/responses`, `GET /health`.
- Stateless, bearer-token auth, no cluster API access, no secrets in the repo.
- Text backend can be **vLLM or Ollama** (any OpenAI-compatible API).
- **Optional management UI** (`/admin`): create/revoke API keys and view token
  usage by hour/day/month/year, backed by Postgres (see below).

## Layout
```
llm-model-router/
├── modal_router.py            # the router (env-configured)
├── admin.html                 # optional management UI (served at /admin)
├── .env.example               # ALL config in one place
├── examples/
│   └── vscode-models.json     # sample VS Code chat.llmProvider config
├── manifests/                 # router k8s manifests (namespace, deploy, svc, secret)
├── ollama/
│   ├── k3s/                   # Ollama on k8s: single + scaled(3) manifests + walkthrough
│   └── docker/                # Ollama with Docker: single + scaled(3) compose examples
├── scripts/                   # deploy.sh / uninstall.sh (k8s)
└── docker-compose.yml         # router with Docker
```

## Quick start
```bash
cp .env.example .env
# edit .env: TEXT_BASE_URL/TEXT_MODEL + VISION_BASE_URL/VISION_MODEL

# (a) Docker router
docker compose up -d

# (b) or Kubernetes router
kubectl apply -f manifests/namespace.yaml
kubectl apply -f manifests/configmap-config.yaml -f manifests/configmap-script.yaml
kubectl apply -f manifests/deployment.yaml -f manifests/service.yaml
```
Then point your OpenAI-compatible client at `http://<host>:8640/v1`
with the `apiKey` you set, and a vision-friendly model id (e.g. `gpt-4o`).

## Management UI / key + usage tracking (optional)

Set `DATABASE_URL` (Postgres) to activate management. End-user requests then
authenticate against API keys stored (SHA-256 **hashed**) in Postgres instead of
the single shared key; every request records token usage. The `/admin` UI is
protected by a **username/password login** (`ADMIN_USER` / `ADMIN_PASSWORD`);
a signed, HttpOnly, SameSite session cookie is set on sign-in. An
`ADMIN_API_KEY` bearer token optionally remains as a fallback for the admin API.

- `GET /admin` — web UI (**Setup** + Keys + Usage + Backends tabs, Chart.js).
  The **Setup** tab renders a ready-to-paste `chat.llmProvider` sample with the
  `/v1` URL auto-filled from the host you opened the page on (a static sample
  lives in `examples/vscode-models.json`).
- `GET /admin/api/keys` — list keys · `POST` — create (returns plaintext once, e.g. `sk-…`) ·
  `PATCH /admin/api/keys/{id}` — enable/disable/expiry · `DELETE .../{id}` — revoke.
- `GET /admin/api/usage?bucket=hour|day|month|year&key_id=<id|all>&from=&to=`
  — per-key aggregated token usage.
- `GET/POST /admin/api/backends` · `PATCH/DELETE /admin/api/backends/{id}`
  — manage the LLM backends (name, kind `text|vision`, base_url/IP, model, enabled)
  live from the UI instead of editing env. The first **enabled** backend of each kind
  is used for routing; adding one makes it active (auto-disabling siblings). The
  env-configured backends are auto-seeded on first start.

Schema (created automatically): `api_keys(id, key_hash, label, enabled, created_at,
last_used_at, expires_at)` and `usage(id, key_id FK, model, prompt_tokens,
completion_tokens, total_tokens, created_at)`. Streaming usage is captured via
`stream_options.include_usage`. When management is unset, the router falls back to
single-shared-key mode (`ROUTER_API_KEY`). Requires `asyncpg` (in `requirements.txt`).

See **[README-DETAIL.md](./README-DETAIL.md)** for the full walkthrough —
including standing up Ollama on **k3s** (single → scaled to 3) and **Docker**,
and wiring a **vLLM/Ollama text-only** backend.
